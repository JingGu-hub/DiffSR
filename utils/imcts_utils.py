# -*- coding: utf-8 -*-
from __future__ import annotations

import bisect
import math
import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple

Path = Tuple[int, ...]

class PrimSet:
    def __init__(self, vocab):
        ar = vocab.arity
        self.arity: List[int] = ar.tolist() if hasattr(ar, "tolist") else list(ar)
        self.names: List[str] = list(vocab.names)
        self.V = len(self.names)
        self.ids: List[int] = list(range(2, self.V))          # 0=PAD, 1=EMPTY
        self.const_id: Optional[int] = vocab.const_id
        self.sincos = frozenset(i for i in self.ids if self.names[i] in ("sin", "cos"))
        self.logs = frozenset(i for i in self.ids if self.names[i] == "log")
        self.exps = frozenset(i for i in self.ids if self.names[i] == "exp")

class ExpState:
    __slots__ = ("ps", "max_depth", "max_unary", "max_const", "max_len",
                 "ops", "stack", "pending", "n_unary", "n_const", "_avail")

    def __init__(self, ps: PrimSet, max_depth: int, max_unary: int, max_const: int, max_len: int):
        self.ps = ps
        self.max_depth = max_depth
        self.max_unary = max_unary
        self.max_const = max_const
        self.max_len = max_len
        self.ops: List[int] = []
        self.stack: List[List[int]] = []      # [op, arity, children_added]
        self.pending = 1
        self.n_unary = 0
        self.n_const = 0
        self._avail: Optional[List[int]] = None

    def clone(self) -> "ExpState":
        c = ExpState.__new__(ExpState)
        c.ps, c.max_depth, c.max_unary = self.ps, self.max_depth, self.max_unary
        c.max_const, c.max_len = self.max_const, self.max_len
        c.ops = self.ops[:]
        c.stack = [e[:] for e in self.stack]
        c.pending, c.n_unary, c.n_const = self.pending, self.n_unary, self.n_const
        c._avail = self._avail
        return c

    def is_terminal(self) -> bool:
        return bool(self.ops) and self.pending == 0

    def available_ops(self) -> List[int]:
        if self._avail is not None:
            return self._avail
        ps, st = self.ps, self.stack
        at_max = self.max_depth > 0 and len(st) == self.max_depth - 1
        top = st[-1][0] if st else None
        in_sincos = any(e[0] in ps.sincos for e in st)
        length = len(self.ops) + self.pending
        out: List[int] = []
        for i in ps.ids:
            k = ps.arity[i]
            if k > 0 and (at_max or length + k > self.max_len):
                continue
            if k == 1 and self.n_unary >= self.max_unary:
                continue
            if i == ps.const_id and self.n_const >= self.max_const:
                continue
            if top is not None:
                if top in ps.logs and i in ps.exps:
                    continue
                if top in ps.exps and i in ps.logs:
                    continue
            if in_sincos and i in ps.sincos:
                continue
            out.append(i)
        self._avail = out
        return out

    def can_add_path(self, path: Sequence[int]) -> bool:
        if not path:
            return self.is_terminal()
        st = self.clone()
        for op in path:
            if st.is_terminal() or op not in st.available_ops():
                return False
            st.add_op(op)
        return st.is_terminal()

    def add_op(self, op: int):
        k = self.ps.arity[op]
        self.ops.append(op)
        if k == 1:
            self.n_unary += 1
        if op == self.ps.const_id:
            self.n_const += 1
        self.pending += k - 1
        self.stack.append([op, k, 0])
        while self.stack and self.stack[-1][2] == self.stack[-1][1]:
            self.stack.pop()
            if self.stack:
                self.stack[-1][2] += 1
        self._avail = None

    def random_fill(self, n_free: Optional[int] = None) -> List[int]:
        path: List[int] = []
        ar = self.ps.arity
        step = 0
        while not self.is_terminal():
            avail = self.available_ops()
            if n_free is not None and step >= n_free:
                avail = [o for o in avail if ar[o] == 0]
            op = random.choice(avail)
            path.append(op)
            self.add_op(op)
            step += 1
        return path


class ExpQueue:
    __slots__ = ("K", "_keys", "_paths", "_seen")

    def __init__(self, K: int):
        self.K = K
        self._keys: List[float] = []
        self._paths: List[Path] = []
        self._seen = set()

    def empty(self) -> bool:
        return not self._keys

    def __len__(self) -> int:
        return len(self._keys)

    def best_reward(self) -> float:
        return self._keys[-1] if self._keys else 0.0

    def may_accept(self, reward: float) -> bool:
        return len(self._keys) < self.K or reward > self._keys[0]

    def append(self, path: Path, reward: float) -> bool:
        if path in self._seen or not self.may_accept(reward):
            return False
        i = bisect.bisect_right(self._keys, reward)
        self._keys.insert(i, reward)
        self._paths.insert(i, path)
        self._seen.add(path)
        if len(self._keys) > self.K:
            self._keys.pop(0)
            self._seen.discard(self._paths.pop(0))
        return True

    def sample(self) -> Tuple[float, Path]:
        i = random.randrange(len(self._keys))
        return self._keys[i], self._paths[i]

    def entries(self) -> List[Tuple[float, Path]]:
        return list(zip(reversed(self._keys), reversed(self._paths)))


class MCTSNode:
    __slots__ = ("parent", "move", "depth", "prefix", "visits", "is_terminal",
                 "queue", "unexpanded", "children")

    def __init__(self, parent: Optional["MCTSNode"], move: int, K: int):
        self.parent = parent
        self.move = move                                   # 走到该节点的算子 token（根为 -1）
        self.depth = 0 if parent is None else parent.depth + 1
        self.prefix: Path = () if parent is None else parent.prefix + (move,)
        self.visits = 0
        self.is_terminal = False
        self.queue = ExpQueue(K)
        self.unexpanded: List[int] = []
        self.children: Dict[int, "MCTSNode"] = {}

    def ucb(self, c: float, gamma: float) -> float:
        q = self.queue.best_reward()
        if self.parent is None or self.visits == 0:
            return q
        t = max(c * math.log(max(self.parent.visits, 1)) / self.visits, 0.0)
        return q + t ** gamma

    def is_leaf(self) -> bool:
        return (not self.children) or bool(self.unexpanded)

    def choose(self, c: float, gamma: float) -> Optional["MCTSNode"]:
        best, best_u = None, -1e30
        for ch in self.children.values():
            if ch.is_terminal and ch.visits > 0:
                continue
            u = ch.ucb(c, gamma)
            if u > best_u:
                best, best_u = ch, u
        if best is None and self.children:
            best = next(iter(self.children.values()))
        return best

    def random_child(self) -> Optional["MCTSNode"]:
        valid = [ch for ch in self.children.values() if not ch.is_terminal]
        if valid:
            return random.choice(valid)
        return next(iter(self.children.values())) if self.children else None

    def backpropagate(self, path: Path, reward: float):
        full = self.prefix + tuple(path)
        cur: Optional[MCTSNode] = self
        while cur is not None:
            if not cur.queue.append(full[cur.depth:], reward):
                break
            cur = cur.parent

    def propagate(self, path: Path, reward: float):
        cur = self
        for i, op in enumerate(path):
            nxt = cur.children.get(op)
            if nxt is None:
                break
            nxt.queue.append(tuple(path[i + 1:]), reward)
            cur = nxt

    def inherit_from_parent(self):
        par = self.parent
        if par is None:
            return
        for r, p in par.queue.entries():
            if p and p[0] == self.move:
                self.queue.append(p[1:], r)


def update_terminal_status(node: MCTSNode):
    cur = node
    while cur is not None and cur.parent is not None:
        par = cur.parent
        all_term = bool(par.children) and not par.unexpanded
        if all_term:
            all_term = all(ch.is_terminal for ch in par.children.values())
        if all_term and not par.is_terminal:
            par.is_terminal = True
            cur = par
        else:
            break


class GPManager:
    def __init__(self, ps: PrimSet):
        self.ps = ps

    def count_const(self, path: Sequence[int]) -> int:
        cid = self.ps.const_id
        return sum(1 for o in path if o == cid)

    def count_unary(self, path: Sequence[int]) -> int:
        ar = self.ps.arity
        return sum(1 for o in path if ar[o] == 1)

    def subtree_size(self, path: Sequence[int], index: int) -> int:
        n = len(path)
        if index >= n:
            return 0
        ar = self.ps.arity
        open_slots, cur = 1, index
        while open_slots > 0 and cur < n:
            open_slots += ar[path[cur]] - 1
            cur += 1
        return cur - index

    def depth_at(self, path: Sequence[int], target: int) -> int:
        if target < 0 or target >= len(path):
            return 0
        ar = self.ps.arity
        stack = [1]
        for i, op in enumerate(path):
            if not stack:
                break
            d = stack.pop()
            if i == target:
                return d
            stack.extend([d + 1] * ar[op])
        return 0

    def expression_depth(self, path: Sequence[int]) -> int:
        if not path:
            return 0
        ar = self.ps.arity
        stack, md = [1], 0
        for op in path:
            if not stack:
                break
            d = stack.pop()
            md = max(md, d)
            stack.extend([d + 1] * ar[op])
        return md

    def _sub_state(self, state: ExpState, max_depth, max_unary, max_const, max_len) -> ExpState:
        return ExpState(self.ps, max_depth, max_unary, max_const, max_len)

    def node_replace(self, state: ExpState, path: List[int], num_replacements: int = 1) -> List[int]:
        ps = self.ps
        new = list(path)
        cc = state.n_const + self.count_const(path)
        for _ in range(num_replacements):
            if not new:
                break
            idx = random.randrange(len(new))
            old = new[idx]
            cands = [s for s in ps.ids
                     if ps.arity[s] == ps.arity[old] and s != old
                     and not (cc >= state.max_const and s == ps.const_id)]
            if cands:
                nw = random.choice(cands)
                new[idx] = nw
                cc += int(nw == ps.const_id) - int(old == ps.const_id)
        return new

    def shrink_mutate(self, state: ExpState, path: List[int]) -> List[int]:
        ar = self.ps.arity
        valid = [i for i, o in enumerate(path) if ar[o] > 0]
        if not valid:
            return list(path)
        idx = random.choice(valid)
        sub = self.subtree_size(path, idx)
        if ar[path[idx]] == 1:
            return list(path[:idx]) + list(path[idx + 1:])
        left_start = idx + 1
        left_size = self.subtree_size(path, left_start)
        if random.random() < 0.5:
            keep = path[left_start:left_start + left_size]
        else:
            right_start = left_start + left_size
            right_size = sub - 1 - left_size
            keep = path[right_start:right_start + right_size]
        return list(path[:idx]) + list(keep) + list(path[idx + sub:])

    def uniform_mutate(self, state: ExpState, path: List[int]) -> List[int]:
        if not path:
            return list(path)
        idx = random.randrange(len(path))
        sub = self.subtree_size(path, idx)
        cur_depth = self.depth_at(path, idx)
        rep_depth = max(1, state.max_depth - cur_depth + 1) if state.max_depth > 0 else 0
        outside = list(path[:idx]) + list(path[idx + sub:])
        rem_unary = state.max_unary - state.n_unary - self.count_unary(outside)
        rem_const = state.max_const - state.n_const - self.count_const(outside)
        len_budget = state.max_len - len(state.ops) - len(outside)
        if len_budget < 1:
            return list(path)
        new_sub = self._sub_state(state, rep_depth, rem_unary, rem_const, len_budget).random_fill()
        return list(path[:idx]) + new_sub + list(path[idx + sub:])

    def insert_mutate(self, state: ExpState, path: List[int]) -> List[int]:
        if not path:
            return list(path)
        ps, ar = self.ps, self.ps.arity
        idx = random.randrange(len(path))
        sub = self.subtree_size(path, idx)
        cur_depth = self.depth_at(path, idx)
        sel_depth = self.expression_depth(path[idx:idx + sub])
        if state.max_depth > 0 and cur_depth + sel_depth > state.max_depth:
            return list(path)
        sib_depth = max(1, state.max_depth - cur_depth) if state.max_depth > 0 else 0
        rem_unary = state.max_unary - state.n_unary - self.count_unary(path)
        rem_const = state.max_const - state.n_const - self.count_const(path)
        cands = [s for s in ps.ids if ar[s] > 0 and not (ar[s] == 1 and rem_unary <= 0)]
        if not cands:
            return list(path)
        op = random.choice(cands)
        if ar[op] == 1:
            return list(path[:idx]) + [op] + list(path[idx:])
        len_budget = state.max_len - len(state.ops) - len(path) - 1
        if len_budget < 1:
            return list(path)
        sib = self._sub_state(state, sib_depth, rem_unary, rem_const, len_budget).random_fill()
        if random.random() < 0.5:
            return list(path[:idx]) + [op] + sib + list(path[idx:])
        return list(path[:idx]) + [op] + list(path[idx:idx + sub]) + sib + list(path[idx + sub:])

    def mutate(self, state: ExpState, path: Sequence[int]) -> List[int]:
        path = list(path)
        choice = random.randrange(4)
        if choice == 0:
            new = self.node_replace(state, path)
        elif choice == 1:
            new = self.shrink_mutate(state, path)
        elif choice == 2:
            new = self.uniform_mutate(state, path)
        else:
            new = self.insert_mutate(state, path)
        if new == path:
            new = self.uniform_mutate(state, path)
        return new

    def crossover(self, p1: Sequence[int], p2: Sequence[int]) -> Tuple[List[int], List[int]]:
        p1, p2 = list(p1), list(p2)
        if not p1 or not p2:
            return p1, p2
        np1, np2 = p1, p2
        for _ in range(8):
            i1, i2 = random.randrange(len(p1)), random.randrange(len(p2))
            s1, s2 = self.subtree_size(p1, i1), self.subtree_size(p2, i2)
            np1 = p1[:i1] + p2[i2:i2 + s2] + p1[i1 + s1:]
            np2 = p2[:i2] + p1[i1:i1 + s1] + p2[i2 + s2:]
            if np1 != p1 or np2 != p2:
                break
        return np1, np2

def jump_mutation(node: MCTSNode, state: ExpState, gp: GPManager,
                  evaluate: Callable[[Sequence[int]], float]) -> float:
    if node.queue.empty():
        return 0.0
    _, old = node.queue.sample()
    new = gp.mutate(state, old)
    if not state.can_add_path(new):
        return 0.0
    reward = evaluate(state.ops + new)
    p = tuple(new)
    node.backpropagate(p, reward)
    node.propagate(p, reward)
    return reward


def jump_crossover(node: MCTSNode, state: ExpState, gp: GPManager,
                   evaluate: Callable[[Sequence[int]], float]) -> float:
    if node.queue.empty():
        return 0.0
    _, e1 = node.queue.sample()
    _, e2 = node.queue.sample()
    np1: List[int] = []
    np2: List[int] = []
    ok1 = ok2 = False
    for _ in range(4):
        np1, np2 = gp.crossover(e1, e2)
        ok1, ok2 = state.can_add_path(np1), state.can_add_path(np2)
        if ok1 or ok2:
            break
    best = 0.0
    for path, ok in ((np1, ok1), (np2, ok2)):
        if not ok:
            continue
        reward = evaluate(state.ops + path)
        p = tuple(path)
        node.backpropagate(p, reward)
        node.propagate(p, reward)
        best = max(best, reward)
    return best


class TreeSearch:

    def __init__(self, ps: PrimSet, gp: GPManager,
                 evaluate: Callable[[Sequence[int]], float],
                 new_state: Callable[[], ExpState],
                 K: int = 500, c: float = 4.0, gamma: float = 0.5,
                 gp_rate: float = 0.2, mutation_rate: float = 0.1,
                 exploration_rate: float = 0.2, n_free: Optional[int] = None):
        self.ps, self.gp = ps, gp
        self.evaluate, self.new_state = evaluate, new_state
        self.K, self.c, self.gamma = K, c, gamma
        self.gp_rate, self.mutation_rate, self.exploration_rate = gp_rate, mutation_rate, exploration_rate
        self.n_free = n_free
        self.root = MCTSNode(None, -1, K)
        self.total_nodes = 1
        self.best_reward = -math.inf

    def expand_node(self, node: MCTSNode, state: ExpState) -> MCTSNode:
        if not node.unexpanded:
            node.unexpanded = list(state.available_ops())
        mv = node.unexpanded.pop(random.randrange(len(node.unexpanded)))
        child = node.children.get(mv)
        if child is None:
            child = MCTSNode(node, mv, self.K)
            node.children[mv] = child
            self.total_nodes += 1
        return child

    def search(self) -> float:
        node = self.root
        node.visits += 1
        state = self.new_state()

        while not node.is_leaf():
            if random.random() < self.gp_rate:
                if random.random() < self.mutation_rate:
                    r = jump_mutation(node, state, self.gp, self.evaluate)
                else:
                    r = jump_crossover(node, state, self.gp, self.evaluate)
                self.best_reward = max(self.best_reward, r)
            if random.random() < self.exploration_rate:
                nxt = node.random_child()
            else:
                nxt = node.choose(self.c, self.gamma)
            if nxt is None:
                break
            node = nxt
            node.visits += 1
            state.add_op(node.move)

        created = False
        if not state.is_terminal():
            node = self.expand_node(node, state)
            node.visits += 1
            state.add_op(node.move)
            created = True

        st = state.clone()
        path = st.random_fill(self.n_free)
        reward = self.evaluate(st.ops)
        self.best_reward = max(self.best_reward, reward)

        if not path:
            node.is_terminal = True
        node.backpropagate(tuple(path), reward)
        update_terminal_status(node)
        if created:
            node.inherit_from_parent()
        return self.best_reward
