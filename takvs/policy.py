"""Decides which KV-cache level to use. Pure logic, no hardware needed."""


class ThermalPolicy:
    """TA-KVS: hysteresis on temperature, one level at a time."""

    def __init__(self, upper_c, lower_c, cooldown_s, max_level=3):
        if lower_c >= upper_c:
            raise ValueError("lower_c must be below upper_c")
        self.upper_c, self.lower_c = upper_c, lower_c
        self.cooldown_s, self.max_level = cooldown_s, max_level
        self.level, self.changed_at = 0, None

    def decide(self, now, temp_c, context_len):
        if self.changed_at is not None and now - self.changed_at < self.cooldown_s:
            return self.level
        new = self.level
        if temp_c >= self.upper_c:
            new = min(self.level + 1, self.max_level)
        elif temp_c < self.lower_c:
            new = max(self.level - 1, 0)
        if new != self.level:
            self.level, self.changed_at = new, now
        return self.level


class FixedPolicy:
    """Baselines 1 and 2: never changes."""

    def __init__(self, level):
        self.level = level

    def decide(self, now, temp_c, context_len):
        return self.level


class ContextPolicy:
    """Baseline 3: looks only at context length, ignores heat."""

    def __init__(self, steps):
        self.steps = steps

    def decide(self, now, temp_c, context_len):
        return sum(context_len >= s for s in self.steps)


def make_policy(name, c):
    if name == "full":
        return FixedPolicy(0)
    if name == "static":
        return FixedPolicy(2)
    if name == "unaware":
        return ContextPolicy(c["unaware_context_steps"])
    if name == "takvs":
        return ThermalPolicy(c["upper_c"], c["lower_c"], c["cooldown_s"])
    raise ValueError(f"unknown policy: {name}")


def evict(tokens, limit, keep_head, keep_fraction):
    """If tokens exceed limit, keep the first keep_head and the newest ones.

    This is position-based eviction (as in StreamingLLM), NOT the
    attention-score eviction of H2O, which needs changes inside llama.cpp.
    """
    if len(tokens) <= limit:
        return tokens
    target = max(int(limit * keep_fraction), keep_head + 1)
    return tokens[:keep_head] + tokens[-(target - keep_head):]
