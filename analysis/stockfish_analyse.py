"""Stockfish analysis of games stored in Supabase (schema chess).

Runs inside GitHub Actions (.github/workflows/stockfish.yml). Talks to the
Supabase Edge Function `chess-sf`, authenticated with the job's GitHub OIDC
token, so no secrets are needed in the repo:
  - action "todo": next unanalysed games for this shard
  - action "save": per-ply evaluations -> chess.moves, marks chess.games.sf_analysed_at

Every position of a game is evaluated once with a fixed node budget; the eval
of the next position is the "after" eval of the move.
"""
import argparse
import json
import math
import os
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed

import chess
import chess.engine

FN_URL = 'https://opufwbpkuofxhfmlqhqq.supabase.co/functions/v1/chess-sf'
PUBLISHABLE_KEY = 'sb_publishable_9GUcLyV1elRRfrxb29n2sg_vYtdTr3L'
MATE_CP = 10000      # mate in n is stored as +/-(MATE_CP - n)
CLAMP_CP = 1000      # evals are clamped to +/-10 pawns for cp_loss
JUDGMENTS = ((0.3, 'blunder'), (0.2, 'mistake'), (0.1, 'inaccuracy'))  # Lichess winning-chance thresholds


# ---------- Edge Function client ----------
def oidc_token():
    # GitHub provides these env vars when the job has `permissions: id-token: write`
    url = os.environ['ACTIONS_ID_TOKEN_REQUEST_URL'] + '&audience=chess-sf'
    req = urllib.request.Request(url, headers={'Authorization': 'bearer ' + os.environ['ACTIONS_ID_TOKEN_REQUEST_TOKEN']})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)['value']


def call(payload):
    last = None
    for attempt in range(6):
        try:
            req = urllib.request.Request(
                FN_URL, data=json.dumps(payload).encode(), method='POST',
                headers={'Content-Type': 'application/json', 'apikey': PUBLISHABLE_KEY, 'x-gh-oidc': oidc_token()})
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.load(r)
        except Exception as e:  # retry network / 5xx errors with backoff
            last = e
            body = getattr(e, 'read', lambda: b'')()
            print(f'call {payload.get("action")} failed (attempt {attempt + 1}): {e} {body[:300]!r}', flush=True)
            time.sleep(5 * (attempt + 1))
    raise last


# ---------- evaluation helpers ----------
def to_cp(pov_score):
    """PovScore -> (cp white POV with mates mapped, mate white POV or None)."""
    s = pov_score.white()
    if s.is_mate():
        m = s.mate()
        if m == 0:  # side to move is mated (should not happen for live positions)
            return 0, None
        return (MATE_CP - abs(m)) * (1 if m > 0 else -1), m
    return s.score(), None


def win_chance(cp):
    """Lichess winning chances on the [-1, 1] scale, white POV."""
    if abs(cp) >= MATE_CP - 1000:
        return 1.0 if cp > 0 else -1.0
    cp = max(-CLAMP_CP, min(CLAMP_CP, cp))
    return 2 / (1 + math.exp(-0.00368208 * cp)) - 1


def clamp(cp):
    return max(-CLAMP_CP, min(CLAMP_CP, cp))


def phase_of(board, ply):
    pieces = sum(len(board.pieces(pt, c)) for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN) for c in (True, False))
    if pieces <= 6:
        return 'endgame', pieces
    return ('opening' if ply <= 20 else 'middlegame'), pieces


# ---------- worker process ----------
_engine = None
_nodes = None


def init_worker(sf_path, nodes, hash_mb):
    global _engine, _nodes
    _engine = chess.engine.SimpleEngine.popen_uci(sf_path)
    _engine.configure({'Threads': 1, 'Hash': hash_mb})
    _nodes = nodes


def evaluate(board):
    """Returns (cp, mate, best_move) for the side-independent white POV."""
    if board.is_checkmate():
        return (-MATE_CP if board.turn == chess.WHITE else MATE_CP), None, None
    if board.is_game_over(claim_draw=False):
        return 0, None, None
    info = _engine.analyse(board, chess.engine.Limit(nodes=_nodes))
    cp, mate = to_cp(info['score'])
    pv = info.get('pv') or [None]
    return cp, mate, pv[0]


def analyse_game(g):
    out = {'lichess_user': g['lichess_user'], 'game_id': g['game_id'], 'nodes': _nodes, 'error': None, 'moves': []}
    try:
        sans = (g.get('moves') or '').split()
        clocks = g.get('clocks_cs') or []
        inc_cs = (g.get('clock_increment_s') or 0) * 100
        my_white = g['my_color'] == 'white'

        board = chess.Board()
        boards, played = [board.copy()], []
        for san in sans:
            mv = board.parse_san(san)
            played.append(mv)
            board.push(mv)
            boards.append(board.copy())

        evals = [evaluate(b) for b in boards]

        for i, mv in enumerate(played):
            b = boards[i]
            white = b.turn == chess.WHITE
            sign = 1 if white else -1
            cp_b, mate_b, best = evals[i]
            cp_a, mate_a, _ = evals[i + 1]
            phase, pieces = phase_of(b, i + 1)
            wc_loss = max(0.0, sign * (win_chance(cp_b) - win_chance(cp_a)))
            judgment = None
            if best is None or mv != best:
                judgment = next((name for th, name in JUDGMENTS if wc_loss >= th), None)
            clock_after = clocks[i] if i < len(clocks) else None
            # first move of each side is not timed on Lichess
            prev_own = clocks[i - 2] if i >= 2 else None
            spent = max(0, prev_own - clock_after + inc_cs) if clock_after is not None and prev_own is not None else None
            out['moves'].append({
                'ply': i + 1,
                'color': 'white' if white else 'black',
                'is_mine': white == my_white,
                'san': sans[i],
                'uci': mv.uci(),
                'fen_before': b.fen(),
                'phase': phase,
                'pieces': pieces,
                'eval_before': cp_b, 'mate_before': mate_b,
                'eval_after': cp_a, 'mate_after': mate_a,
                'best_uci': best.uci() if best else None,
                'best_san': b.san(best) if best else None,
                'cp_loss': max(0, sign * (clamp(cp_b) - clamp(cp_a))),
                'wc_loss': round(wc_loss, 3),
                'judgment': judgment,
                'clock_after_cs': clock_after,
                'time_spent_cs': spent,
            })
    except Exception as e:  # keep the game marked so it is not retried forever
        out['error'] = f'{type(e).__name__}: {e}'[:500]
        out['moves'] = []
    return out


# ---------- main loop ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--shards', type=int, default=1)
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 2)
    ap.add_argument('--nodes', type=int, default=400_000)
    ap.add_argument('--hash', type=int, default=64)
    ap.add_argument('--minutes', type=float, default=300, help='stop fetching new games after this many minutes')
    ap.add_argument('--stockfish', default=os.environ.get('SF_PATH', '/usr/games/stockfish'))
    a = ap.parse_args()

    deadline = time.time() + a.minutes * 60
    done = errors = 0
    t0 = time.time()
    print(f'shard {a.shard}/{a.shards}, workers {a.workers}, nodes {a.nodes}', flush=True)
    with ProcessPoolExecutor(a.workers, initializer=init_worker, initargs=(a.stockfish, a.nodes, a.hash)) as ex:
        while time.time() < deadline:
            todo = call({'action': 'todo', 'shard': a.shard, 'shards': a.shards, 'limit': a.workers * 5})
            if not todo:
                break
            buf = []
            for f in as_completed([ex.submit(analyse_game, g) for g in todo]):
                r = f.result()
                errors += bool(r['error'])
                buf.append(r)
                if len(buf) >= 5:
                    call({'action': 'save', 'games': buf})
                    done += len(buf)
                    buf = []
            if buf:
                call({'action': 'save', 'games': buf})
                done += len(buf)
            print(f'{done} games analysed ({errors} errors), {(time.time() - t0) / 60:.1f} min', flush=True)
    print(f'finished: {done} games, {errors} errors', flush=True)


if __name__ == '__main__':
    main()
