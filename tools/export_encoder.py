"""Export the GRU weights as browser-usable JS (web/encoder_gru.js)."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "artifacts", "encoder_gru.json")
DST = os.path.join(ROOT, "web", "encoder_gru.js")


def fmt(v):
    if isinstance(v, list):
        return "[" + ",".join(fmt(x) for x in v) + "]"
    return repr(round(float(v), 4))


def main() -> None:
    d = json.load(open(SRC, encoding="utf-8"))
    lines = [
        "/* Courage (勇气) 5.0 - GRU sequence encoder weights (trained by courage/learning/seq_encoder.py)",
        f" * Architecture: single-layer GRU(hidden={d['hidden']}) + sigmoid output -> 14 belief factors",
        " * Input: one-hot(9+9) of (own, opp) move sequences, stepped forward; take the last step.",
        " */",
        "(function (g) {",
        "  const E = {",
        '    arch: "gru",',
        f"    hidden: {d['hidden']},",
    ]
    for k in ["Wz", "Uz", "bz", "Wr", "Ur", "br", "Wn", "Un", "bn", "Wo", "bo"]:
        lines.append(f"    {k}: {fmt(d[k])},")
    lines += [
        "  };",
        "  g.CourageEncoder = E;",
        "  if (typeof module !== 'undefined' && module.exports) module.exports = E;",
        "})(typeof window !== 'undefined' ? window : globalThis);",
        "",
    ]
    open(DST, "w", encoding="utf-8").write("\n".join(lines))
    print(f"written {DST}  {os.path.getsize(DST)/1024:.1f} KB")


if __name__ == "__main__":
    main()
