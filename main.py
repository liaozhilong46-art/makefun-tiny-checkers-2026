"""English draughts rules and Make.fun HTTP player."""

import json
import os
from dataclasses import dataclass
from urllib.request import Request, urlopen


SQUARES = tuple(
    f"{chr(97 + 2 * (index % 4) + (index // 4) % 2)}{index // 4 + 1}"
    for index in range(32)
)
INDEX = {square: index for index, square in enumerate(SQUARES)}
BLACK, WHITE = 0, 1
MAN = ("b", "w")
KING = ("B", "W")


def geometry():
    steps, jumps = {}, {}
    for piece in "bBwW":
        directions = (-1, 1) if piece.isupper() else ((1,) if piece == "b" else (-1,))
        steps[piece], jumps[piece] = [], []
        for square in SQUARES:
            file, rank = map(ord, square)
            neighbors, captures = [], []
            for dr in directions:
                for df in (-1, 1):
                    near = INDEX.get(chr(file + df) + chr(rank + dr))
                    far = INDEX.get(chr(file + 2 * df) + chr(rank + 2 * dr))
                    if near is not None:
                        neighbors.append(near)
                    if far is not None:
                        captures.append((near, far))
            steps[piece].append(tuple(neighbors))
            jumps[piece].append(tuple(captures))
    return steps, jumps


STEPS, JUMPS = geometry()


@dataclass(frozen=True, slots=True)
class Move:
    path: tuple
    captured: tuple
    piece: str
    crowned: bool

    @property
    def notation(self):
        return "".join(SQUARES[index] for index in self.path)


def crowns(piece, index):
    return (piece == "b" and index >= 28) or (piece == "w" and index < 4)


@dataclass(slots=True)
class State:
    board: list
    side: int
    quiet: int
    plies: int
    max_plies: int

    @classmethod
    def parse(cls, position, plies, max_plies):
        board, side, quiet = position.split()
        return cls(list(board), MAN.index(side), int(quiet), plies, max_plies)

    @property
    def position(self):
        return f"{''.join(self.board)} {MAN[self.side]} {self.quiet}"

    def apply(self, move):
        previous_quiet = self.quiet
        self.board[move.path[0]] = "."
        for index, _ in move.captured:
            self.board[index] = "."
        self.board[move.path[-1]] = move.piece.upper() if move.crowned else move.piece
        self.quiet = 0 if move.captured else previous_quiet + 1
        self.side ^= 1
        self.plies += 1
        return previous_quiet

    def undo(self, move, previous_quiet):
        self.board[move.path[-1]] = "."
        self.board[move.path[0]] = move.piece
        for index, piece in move.captured:
            self.board[index] = piece
        self.quiet = previous_quiet
        self.side ^= 1
        self.plies -= 1


def capture_paths(board, piece, enemy, path, captured, result):
    start = path[-1]
    continued = False
    for middle, end in JUMPS[piece][start]:
        victim = board[middle]
        if victim not in enemy or board[end] != ".":
            continue
        continued = True
        board[start], board[middle], board[end] = ".", ".", piece
        next_path = (*path, end)
        next_captured = (*captured, (middle, victim))
        try:
            capture_paths(board, piece, enemy, next_path, next_captured, result)
        finally:
            board[start], board[middle], board[end] = piece, victim, "."
    if captured and not continued:
        result.append(Move(path, captured, piece, crowns(piece, start)))


def board_moves(state):
    board = state.board
    own = (MAN[state.side], KING[state.side])
    enemy = (MAN[state.side ^ 1], KING[state.side ^ 1])
    pieces = [(index, piece) for index, piece in enumerate(board) if piece in own]
    captures = []
    for index, piece in pieces:
        capture_paths(board, piece, enemy, (index,), (), captures)
    if captures:
        return captures
    return [
        Move((index, end), (), piece, crowns(piece, end))
        for index, piece in pieces
        for end in STEPS[piece][index]
        if board[end] == "."
    ]


def terminal(state, moves):
    """Return (reason, winner), or None during play."""
    if state.quiet >= 40:
        return "no_capture", None
    if not moves:
        return "no_moves", state.side ^ 1
    if state.plies >= state.max_plies:
        return "ply_cap", None
    return None


def choose_move(state, official_moves):
    by_notation = {move.notation: move for move in board_moves(state)}
    candidates = sorted(official_moves)
    # The server remains authoritative even if its list differs from ours.
    return next((text for text in candidates if text in by_notation), candidates[0])


def next_request(response):
    match response["status"]:
        case "done":
            return None
        case "over":
            return "/game", {}
        case "your_move":
            state = State.parse(response["position"], response["plies"], response["max_plies"])
            move = choose_move(state, response["legal_moves"])
            return "/move", {"game": response["game"], "move": move}
        case status:
            raise RuntimeError(f"Unexpected game status: {status!r}")


def play(post):
    request = "/game", {}
    while request is not None:
        response = post(*request)
        request = next_request(response)
    return response


def main():
    base_url = os.environ["MAKEFUN_ENV_URL"].rstrip("/")

    def post(route, payload):
        request = Request(
            base_url + route,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request) as response:
            return json.load(response)

    play(post)


if __name__ == "__main__":
    main()
