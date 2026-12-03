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
NODE_BUDGET = 8_000
TABLE_CAPACITY = 32_768
WIN_SCORE = 100_000
INFINITY = WIN_SCORE + 1
EXACT, LOWER, UPPER = "exact", "lower", "upper"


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


def board_moves(state, quiet_leaf=False):
    board = state.board
    own = (MAN[state.side], KING[state.side])
    enemy = (MAN[state.side ^ 1], KING[state.side ^ 1])
    pieces = [(index, piece) for index, piece in enumerate(board) if piece in own]
    captures = []
    for index, piece in pieces:
        capture_paths(board, piece, enemy, (index,), (), captures)
    if captures:
        return captures
    if quiet_leaf:
        for index, piece in pieces:
            if any(board[end] == "." for end in STEPS[piece][index]):
                return True
        return False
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


def state_key(state):
    return ("".join(state.board), state.side, state.quiet, state.plies, state.max_plies)


def evaluate(state):
    score = pieces = material_margin = 0
    for index, piece in enumerate(state.board):
        if piece == ".":
            continue
        row, offset = divmod(index, 4)
        file = 2 * offset + row % 2
        black = piece in ("b", "B")
        advancement = row if black else 7 - row
        pieces += 1
        material = 180 if piece.isupper() else 100
        material_margin += material if black else -material
        value = material if piece.isupper() else material + 2 * advancement
        value += 3 * (2 <= row <= 5 and 2 <= file <= 5)
        score += value if black else -value
    if state.quiet > 20 and abs(material_margin) >= 100 and pieces <= 6:
        # Use only the rule's no-capture count. Discount material evenly for both sides.
        adjusted = abs(material_margin) * (40 - state.quiet) // 20
        score += (adjusted - abs(material_margin)) * (1 if material_margin > 0 else -1)
    return score if state.side == BLACK else -score


@dataclass(frozen=True, slots=True)
class Entry:
    depth: int
    score: int
    bound: str
    best: Move


class BudgetExhausted(Exception):
    pass


class Search:
    def __init__(self, root_plies, budget, table_capacity=TABLE_CAPACITY):
        self.root_plies = root_plies
        self.budget = budget
        self.table_capacity = table_capacity
        self.table = {}
        self.nodes = 0
        self.completed_depth = 0

    def negamax(self, state, depth, alpha, beta, root_moves=None, previous_best=None):
        if self.nodes >= self.budget:
            raise BudgetExhausted
        self.nodes += 1
        if state.quiet >= 40:
            return 0, None
        moves = board_moves(state, quiet_leaf=depth == 0) if root_moves is None else root_moves
        end = terminal(state, moves)
        if end is not None:
            _, winner = end
            return (0 if winner is None else state.plies - self.root_plies - WIN_SCORE), None
        if moves is True or (depth == 0 and not moves[0].captured):
            return evaluate(state), None

        key = state_key(state)
        entry = self.table.get(key)
        if entry is not None and entry.depth >= depth:
            if (entry.bound == EXACT
                or (entry.bound == LOWER and entry.score >= beta)
                or (entry.bound == UPPER and entry.score <= alpha)):
                return entry.score, entry.best

        alpha_original = alpha
        cached_best = entry.best if entry else None

        def order(move):
            capture_value = sum(180 if piece.isupper() else 100 for _, piece in move.captured)
            return (move != previous_best, move != cached_best,
                    -capture_value, not move.crowned, move.path)

        best, best_score = None, -INFINITY
        for move in sorted(moves, key=order):
            previous_quiet = state.apply(move)
            try:
                reply_score, _ = self.negamax(state, max(0, depth - 1), -beta, -alpha)
            finally:
                state.undo(move, previous_quiet)
            score = -reply_score
            if score > best_score:
                best, best_score = move, score
            alpha = max(alpha, score)
            if alpha >= beta:
                break

        if ((entry is not None and depth >= entry.depth)
            or (entry is None and len(self.table) < self.table_capacity)):
            bound = UPPER if best_score <= alpha_original else LOWER if best_score >= beta else EXACT
            self.table[key] = Entry(depth, best_score, bound, best)
        return best_score, best

    def deepen(self, state, moves):
        best = moves[0]
        for depth in range(1, state.max_plies - state.plies + 1):
            try:
                score, candidate = self.negamax(state, depth, -INFINITY, INFINITY, moves, best)
            except BudgetExhausted:
                break
            if candidate is None:
                break
            best = candidate
            self.completed_depth = depth
            if abs(score) >= WIN_SCORE - (state.max_plies - self.root_plies):
                break
        return best


def choose_move(state, official_moves):
    candidates = sorted(official_moves)
    if len(candidates) == 1:
        return candidates[0]
    by_notation = {move.notation: move for move in board_moves(state)}
    moves = [by_notation[text] for text in candidates if text in by_notation]
    if len(moves) < 2:
        return moves[0].notation if moves else candidates[0]
    best = Search(state.plies, NODE_BUDGET).deepen(state, moves)
    # Use the string supplied by the server for the full path.
    return candidates[candidates.index(best.notation)]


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
