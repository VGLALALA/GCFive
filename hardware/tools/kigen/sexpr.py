"""Minimal S-expression reader/writer for KiCad files."""

import re


class Sym(str):
    """An unquoted atom."""

    pass


_tok = re.compile(r'\s*(?:(\()|(\))|"((?:\\.|[^"\\])*)"|([^\s()"]+))', re.S)


def parse(text):
    stack = [[]]
    pos = 0
    n = len(text)
    while True:
        m = _tok.match(text, pos)
        if not m:
            break
        pos = m.end()
        if m.group(1):
            stack.append([])
        elif m.group(2):
            t = stack.pop()
            stack[-1].append(t)
        elif m.group(3) is not None:
            stack[-1].append(m.group(3).replace('\\"', '"').replace("\\\\", "\\"))
        else:
            stack[-1].append(Sym(m.group(4)))
        if pos >= n:
            break
    return stack[0][0] if len(stack[0]) == 1 else stack[0]


def q(s):
    return (
        '"'
        + str(s).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
        + '"'
    )


def fmt_num(v):
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return str(v)
    s = ("%.4f" % v).rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def dump(e, indent=0):
    if isinstance(e, list):
        if not e:
            return "()"
        simple = all(not isinstance(x, list) for x in e)
        head = dump(e[0])
        if simple:
            return "(" + " ".join(dump(x) for x in e) + ")"
        parts = ["(" + head]
        for x in e[1:]:
            if isinstance(x, list):
                parts.append("\n" + "\t" * (indent + 1) + dump(x, indent + 1))
            else:
                parts.append(" " + dump(x))
        return "".join(parts) + "\n" + "\t" * indent + ")"
    if isinstance(e, Sym):
        return str(e)
    if isinstance(e, (int, float)) and not isinstance(e, bool):
        return fmt_num(e)
    if isinstance(e, bool):
        return "yes" if e else "no"
    return q(e)


def find(e, key):
    for x in e:
        if isinstance(x, list) and x and x[0] == key:
            return x
    return None


def findall(e, key):
    return [x for x in e if isinstance(x, list) and x and x[0] == key]
