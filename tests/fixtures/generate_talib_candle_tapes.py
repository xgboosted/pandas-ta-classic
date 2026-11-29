"""Freeze the predicate tapes of TA-Lib's own candlestick regression test.

TA-Lib's ``test_candlestick.c`` builds, for each candle pattern, bars on
which the pattern fires, and for every condition of the pattern a variant
in which only that condition is false (MC/DC: each decision boundary is
crossed in both directions). Those bars are what a comparison on market
data lacks: on ``SPY_D`` a pattern fires on a few bars, and a ``<`` that
should be ``<=`` is never put to the test. This script writes the bars and
TA-Lib's output for them to ``tests/fixtures/talib_candle_tapes.json``;
``tests/oracle/test_talib_candle_tapes.py`` compares the native patterns
with it, without TA-Lib installed.

The tapes exist only inside the C test, so the C test is built with a dump
added. On Linux (WSL works), with a C compiler and CMake:

    git clone --depth 1 --branch v0.8.3 https://github.com/TA-Lib/ta-lib.git
    python -m tests.fixtures.generate_talib_candle_tapes patch ta-lib/src/tools/ta_regtest/ta_test_func/test_candlestick.c
    cmake -S ta-lib -B ta-lib/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF
    cmake --build ta-lib/build --target ta_regtest
    cd ta-lib/build/bin && PB_DUMP=/tmp/tapes.jsonl ./ta_regtest --function=CDL
    python -m tests.fixtures.generate_talib_candle_tapes freeze /tmp/tapes.jsonl --tag v0.8.3 --commit <sha>

``ta_regtest`` must report "All tests succeeded": a tape is frozen only from
a run in which TA-Lib's own expectations held. Use the TA-Lib release the
``ta-lib`` Python package of the ``oracle`` extra wraps. TA-Lib is BSD
licensed; the fixture names the release and commit it was taken from.
"""

import argparse
import json
from pathlib import Path

_OUT_PATH = Path(__file__).parent / "talib_candle_tapes.json"
_SOURCE = "src/tools/ta_regtest/ta_test_func/test_candlestick.c"

# Appended before pb_check(): writes one JSON line per tape to $PB_DUMP.
_DUMP_C = r'''
static void pb_dump_str( FILE *f, const char *s )
{
   fputc('"', f);
   for( ; s && *s; s++ ) { if( *s=='"' || *s=='\\' ) fputc('\\', f); if( (unsigned char)*s >= 32 ) fputc(*s, f); }
   fputc('"', f);
}
static void pb_dump_arr( FILE *f, const char *key, const double *a, int n )
{
   int k; fprintf(f, ",\"%s\":[", key);
   for( k=0; k<n; k++ ) fprintf(f, "%s%.17g", k ? "," : "", a[k]);
   fputc(']', f);
}
static void pb_dump( const char *name, double penetration, TA_RetCode rc, const int *out, int begIdx, int nb )
{
   const char *p = getenv("PB_DUMP");
   FILE *f; int k;
   if( !p || !(f = fopen(p, "a")) ) return;
   fprintf(f, "{\"name\":"); pb_dump_str(f, name);
   if( penetration >= 0 ) fprintf(f, ",\"penetration\":%.17g", penetration);
   fprintf(f, ",\"rc\":%d,\"beg\":%d,\"bars\":%d", (int)rc, begIdx, pbCur);
   pb_dump_arr(f, "open", pbO, pbCur); pb_dump_arr(f, "high", pbH, pbCur);
   pb_dump_arr(f, "low", pbL, pbCur); pb_dump_arr(f, "close", pbC, pbCur);
   fprintf(f, ",\"out\":[");
   for( k=0; k<nb; k++ ) fprintf(f, "%s%d", k ? "," : "", out[k]);
   fprintf(f, "],\"expect\":[");
   for( k=0; k<pbNe; k++ ) { fprintf(f, "%s[%d,%d,", k ? "," : "", pbEi[k], pbEv[k]); pb_dump_str(f, pbEl[k]); fputc(']', f); }
   fprintf(f, "]}\n");
   fclose(f);
}

'''
_ANCHOR = "static ErrorNumber pb_check( const char *name, PbCdlFn fn )\n{"
_CALLS = {
    "   rc = fn(0, pbCur-1, pbO, pbH, pbL, pbC, &begIdx, &nb, out);\n": "   pb_dump(name, -1.0, rc, out, begIdx, nb);\n",
    "   rc = fn(0, pbCur-1, pbO, pbH, pbL, pbC, penetration, &begIdx, &nb, out);\n": "   pb_dump(name, penetration, rc, out, begIdx, nb);\n",
}


def patch(path: Path) -> None:
    """Add the dump to TA-Lib's test_candlestick.c."""
    source = path.read_text(encoding="utf-8")
    if "pb_dump(" in source:
        raise SystemExit(f"{path} is patched already")
    if source.count(_ANCHOR) != 1:
        raise SystemExit(f"{path}: pb_check() not found once; the C test changed, update this script")
    source = source.replace(_ANCHOR, _DUMP_C + _ANCHOR)
    for call, dump in _CALLS.items():
        if call not in source:
            raise SystemExit(f"{path}: {call.strip()!r} not found; the C test changed, update this script")
        source = source.replace(call, call + dump)
    path.write_text("#include <stdlib.h>\n" + source, encoding="utf-8")


def freeze(dump: Path, tag: str, commit: str) -> None:
    """Write the fixture from the JSON lines the patched C test dumped."""
    tapes = []
    for line in dump.read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        if raw["rc"] != 0:
            raise SystemExit(f"{raw['name']}: TA-Lib returned {raw['rc']} on its own tape")
        out = [0] * raw["bars"]
        out[raw["beg"] : raw["beg"] + len(raw["out"])] = raw["out"]
        tape = {"pattern": raw["name"][3:].lower(), "talib": raw["name"]}
        if "penetration" in raw:
            tape["penetration"] = raw["penetration"]
        tape.update({key: raw[key] for key in ("open", "high", "low", "close")})
        tape["expected"] = out
        tape["cases"] = raw["expect"]  # [bar, value, what the C test says the bar checks]
        tapes.append(tape)
    source = {"repository": "https://github.com/TA-Lib/ta-lib", "tag": tag, "commit": commit, "file": _SOURCE, "license": "BSD-3-Clause"}
    lines = ",\n".join(json.dumps(tape, separators=(",", ":")) for tape in tapes)
    _OUT_PATH.write_text(f'{{"source":{json.dumps(source)},\n"tapes":[\n{lines}\n]}}\n', encoding="utf-8")
    print(f"{len(tapes)} tapes, {sum(len(t['expected']) for t in tapes)} bars -> {_OUT_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("patch", help="add the dump to test_candlestick.c")
    p.add_argument("path", type=Path)
    f = sub.add_parser("freeze", help="write the fixture from the dump")
    f.add_argument("dump", type=Path)
    f.add_argument("--tag", required=True)
    f.add_argument("--commit", required=True)
    args = parser.parse_args()
    if args.command == "patch":
        patch(args.path)
    else:
        freeze(args.dump, args.tag, args.commit)


if __name__ == "__main__":
    main()
