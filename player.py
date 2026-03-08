# Student: Nour Alassali
# Course: INFOMTALC2026

# player.py
import os
import chess
import torch
from typing import Optional, List
from transformers import AutoTokenizer, AutoModelForCausalLM

try:
    from chess_tournament import Player
except ImportError:
    # A  fallback for another possible layout
    from chess_exam.chess_tournament import Player

class TransformerPlayer(Player):
    """
    Transformer chess player using Qwen2.5 with simple heuristics.

    1) generate all legal moves using python-chess
    2) score them with simple heuristics
    3) rerank the best candidates using language model
    """

    def __init__(self, name: str = "Nour_ChessPlayer"):
        super().__init__(name)

        # Model to score moves
        self.model_id = os.environ.get("CHESS_PLAYER_MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")
        self.fallback_model_id = "distilgpt2"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.tokenizer = None
        self.model = None
        self.use_lm = self._load_model()

        # Weights
        self.w_lm = 0.45
        self.w_heur = 1.6

        # score top candidates by heuristic first (for speed)
        self.max_candidates = 12

        self.piece_values = {
            chess.PAWN: 1.0,
            chess.KNIGHT: 3.2,
            chess.BISHOP: 3.3,
            chess.ROOK: 5.1,
            chess.QUEEN: 9.0,
            chess.KING: 0.0,
        }

    def _load_model(self) -> bool:
        for candidate in (self.model_id, self.fallback_model_id):
            try:
                tokenizer = AutoTokenizer.from_pretrained(candidate)
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token

                model = AutoModelForCausalLM.from_pretrained(candidate)
                model.to(self.device)
                model.eval()

                self.model_id = candidate
                self.tokenizer = tokenizer
                self.model = model
                return True
            except Exception:
                continue

        return False

    def get_move(self, fen: str) -> Optional[str]:
        try:
            board = chess.Board(fen)
        except Exception:
            return None

        legal = list(board.legal_moves)
        if not legal:
            return None

        # Always checkmate if possible
        for move in legal:
            tmp = board.copy(stack=False)
            tmp.push(move)
            if tmp.is_checkmate():
                return move.uci()

        # Rank all legal moves quickly using heuristics
        ranked_moves = sorted(legal, key=lambda m: self._fast_heuristic(board, m), reverse=True)
        candidates = ranked_moves[: min(self.max_candidates, len(ranked_moves))]

        # Rescore best candidates with more detailed heuristics
        heur_scores = [self._detailed_heuristic(board, move) for move in candidates]

        # let LM rerank shortlist
        if self.use_lm and len(candidates) > 1:
            lm_scores = [self._lm_logprob_next_move(fen, move.uci()) for move in candidates]
            norm_h = self._normalize(heur_scores)
            norm_lm = self._normalize(lm_scores)
            blended = [self.w_heur * h + self.w_lm * lm for h, lm in zip(norm_h, norm_lm)]
        else:
            blended = heur_scores

        # Pick move with the best final score
        best = max(
            zip(blended, heur_scores, candidates),
            key=lambda x: (x[0], x[1], x[2].uci()),
        )[2]
        return best.uci()

    # Heuristics scoring functions
    def _fast_heuristic(self, board: chess.Board, move: chess.Move) -> float:
        score = 0.0
        us = board.turn

        if board.is_capture(move):
            score += self._capture_bonus(board, move)

        if move.promotion:
            score += 3.0 + self.piece_values.get(move.promotion, 0.0)

        tmp = board.copy(stack=False)
        tmp.push(move)
        if tmp.is_checkmate():
            return 1_000_000.0
        if tmp.is_check():
            score += 1.0

        moved_piece = tmp.piece_at(move.to_square)
        if moved_piece is not None:
            opp_attackers = len(tmp.attackers(tmp.turn, move.to_square))
            our_defenders = len(tmp.attackers(us, move.to_square))
            if opp_attackers > our_defenders:
                score -= 0.9 * self._piece_value(moved_piece)

        # Prefer limiting opponent movability.
        score += 0.02 * (32 - tmp.legal_moves.count())
        return score

    def _detailed_heuristic(self, board: chess.Board, move: chess.Move) -> float:
        us = board.turn
        score = self._fast_heuristic(board, move)

        tmp = board.copy(stack=False)
        tmp.push(move)

        # Penalize moves that leave the piece undefended
        moved_piece = tmp.piece_at(move.to_square)
        if moved_piece is not None:
            opp_attackers = len(tmp.attackers(tmp.turn, move.to_square))
            our_defenders = len(tmp.attackers(us, move.to_square))
            if opp_attackers > 0 and our_defenders == 0:
                score -= 1.5 * self._piece_value(moved_piece)

        # Avoid allowing opponent mate in one.
        if self._opponent_has_mate_in_one(tmp):
            score -= 500.0

        # Material delta from our perspective.
        score += 0.12 * (self._material_balance(tmp, us) - self._material_balance(board, us))

        # Mild center preference.
        if move.to_square in (chess.D4, chess.E4, chess.D5, chess.E5):
            score += 0.25

        # small penalty for immediate draw when no need.
        if tmp.is_stalemate() or tmp.is_insufficient_material():
            score -= 1.5

        return score

    def _piece_value(self, piece: Optional[chess.Piece]) -> float:
        if piece is None:
            return 0.0
        return self.piece_values.get(piece.piece_type, 0.0)

    def _capture_bonus(self, board: chess.Board, move: chess.Move) -> float:
        attacker = board.piece_at(move.from_square)
        if board.is_en_passant(move):
            captured_value = self.piece_values[chess.PAWN]
        else:
            captured = board.piece_at(move.to_square)
            captured_value = self._piece_value(captured)
        return 1.1 * captured_value - 0.25 * self._piece_value(attacker)

    def _material_balance(self, board: chess.Board, color: bool) -> float:
        total = 0.0
        for _, p in board.piece_map().items():
            v = self._piece_value(p)
            total += v if p.color == color else -v
        return total

    def _opponent_has_mate_in_one(self, board_after_our_move: chess.Board) -> bool:
        for reply in board_after_our_move.legal_moves:
            board_after_our_move.push(reply)
            is_mate = board_after_our_move.is_checkmate()
            board_after_our_move.pop()
            if is_mate:
                return True
        return False

    def _normalize(self, values: List[float]) -> List[float]:
        if not values:
            return []
        mn = min(values)
        mx = max(values)
        if abs(mx - mn) < 1e-9:
            return [0.0 for _ in values]
        return [(v - mn) / (mx - mn) for v in values]

    # LM scoring:
    @torch.no_grad()
    def _lm_logprob_next_move(self, fen: str, uci_move: str) -> float:
        """
        how likely lm thinks this move is.

        We append move to a prompt containing the FEN and compute
        average token log-probability for the move.
        """
        if not self.use_lm or self.model is None or self.tokenizer is None:
            return 0.0

        try:
            prompt = (
                "You are a strong chess assistant.\n"
                "Output one best legal move in UCI format only.\n"
                f"FEN: {fen}\n"
                "Move:"
            )
            target = " " + uci_move

            enc_prompt = self.tokenizer(prompt, return_tensors="pt")
            enc_full = self.tokenizer(prompt + target, return_tensors="pt")

            input_ids = enc_full["input_ids"].to(self.device)
            out = self.model(input_ids=input_ids)
            logits = out.logits

            prompt_len = enc_prompt["input_ids"].shape[1]
            full_ids = enc_full["input_ids"][0].to(self.device)

            logprob = 0.0
            for pos in range(prompt_len, full_ids.shape[0]):
                token_id = full_ids[pos].item()
                prev_logits = logits[0, pos - 1]
                logp = torch.log_softmax(prev_logits, dim=-1)[token_id].item()
                logprob += logp

            n_tokens = full_ids.shape[0] - prompt_len
            return logprob / max(1, n_tokens)
        except Exception:
            return 0.0