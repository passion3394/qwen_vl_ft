"""GRPO 奖励函数，用来替换仓库的 src/train/reward_funcs.py（先备份原文件）。

仓库的 train_grpo.py 会自动加载 train.reward_funcs 里所有名字以 _reward 结尾的函数，所以这个文件只放要用的奖励。
参考答案（数据里 gpt 回答的 value，开了 --enable_reasoning 时前面还带推理）和模型输出都取最后一个
<answer>…</answer> 里的内容作为最终答案：
- 参考答案是选项字母（A–H）时，比较字母；
- 否则先做规范化后的字符串比较，再尝试用 math_verify 判断数学上是否等价。
"""
import re

try:
    from math_verify import parse, verify
except ImportError:  # 没装 math_verify 时只做字符串比较
    parse = verify = None

_ANSWER = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.S | re.I)
_LETTER = re.compile(r"^\(?([A-H])\)?(?:[.:)\s]|$)")


def _final_answer(text):
    """最后一个 <answer>…</answer> 的内容；没有标签时取 </think> 之后的部分。"""
    text = text or ""
    found = _ANSWER.findall(text)
    if found:
        return found[-1].strip()
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.strip()


def _norm(s):
    return re.sub(r"\s+", " ", s.strip().strip(".").lower())


def _letter(s):
    m = _LETTER.match(s.strip())
    return m.group(1).upper() if m else None


def accuracy_reward(completions, assistant, **kwargs):
    rewards = []
    for completion, sol in zip(completions, assistant):
        pred, gold = _final_answer(completion), _final_answer(sol)
        gold_letter = _letter(gold)
        if gold_letter is not None:
            rewards.append(float(_letter(pred) == gold_letter))
        elif _norm(pred) == _norm(gold):
            rewards.append(1.0)
        elif parse is not None:
            try:
                rewards.append(float(verify(parse(gold), parse(pred))))
            except Exception:  # noqa: BLE001
                rewards.append(0.0)
        else:
            rewards.append(0.0)
    return rewards


def format_reward(completions, **kwargs):
    """输出里恰好有一对 <answer></answer> 得 1 分，否则 0 分。"""
    return [1.0 if len(_ANSWER.findall(c or "")) == 1 else 0.0 for c in completions]
