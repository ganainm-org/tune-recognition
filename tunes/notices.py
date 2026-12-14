"""The notices a result page shows for the collections it draws on (``tunes.recognise build --notice NAME``).

The notice of a collection is part of its index (``info["attribution"]``), the page prints every notice once, with the URLs as
links. They live here, in one place, so that a build cannot go out with a placeholder instead of the text (the index of
thesession.org once did: the page showed ``<the ODbL notice>`` literally).

**O'Neill's.**  The books are out of copyright, the ABC transcriptions are copyrighted 1997-2000 by their contributors and "may be
downloaded and used if the transcribers are credited" (John Chambers' pages): each result names its transcriber, this notice names
the collection and where it is.

**The Nottingham Music Database.**  The ABC is the Nottingham Music Database as kept on abc.sourceforge.net (the database is
maintained by Eric Foxley, converted to ABC with NMD2ABC by Jay Glanville and some perl scripts, edited by Seymour Shlien, the ABC
collection kept by James Allwright, the page states no terms of use, and says the rights in the Ashover collection reside with Mick Peat).
The copy this library reads is Jukedeck's cleaned version (``jukedeck/nottingham-dataset``, 2017), "released under the GNU GPLv3 license".
The notice names the people, the database, the cleaned copy and the licence.
"""

from __future__ import annotations

import re
import sys

ONEILLS = (
    'Tunes from O\'Neill\'s "The Dance Music of Ireland" and "Music of Ireland", as transcribed in ABC by volunteers '
    "(the Dance Music by Frank Nordberg) and kept by John Chambers: https://trillian.mit.edu/~jc/music/book/ONeills/. "
    "The books are out of copyright, the transcriptions are copyrighted 1997-2000 by the transcribers, who are named with each tune."
)

NOTTINGHAM = (
    "Tunes from the Nottingham Music Database (http://abc.sourceforge.net/NMD/): the database maintained by Eric Foxley, converted to ABC "
    "with NMD2ABC by Jay Glanville, edited by Seymour Shlien, the ABC collection maintained by James Allwright. "
    "The cleaned copy is by Jukedeck (https://github.com/jukedeck/nottingham-dataset), released under the GNU General Public License v3 "
    "(https://www.gnu.org/licenses/gpl-3.0.html)."
)

NOTICES = {"oneills": ONEILLS, "nottingham": NOTTINGHAM}


def check(text: str) -> str:
    """``text`` if it can be shown as a notice, a placeholder such as ``<the ODbL notice>`` is refused (the page shows text as it is)."""
    if re.search(r"<[^<>\s][^<>]*>", text):
        raise ValueError(
            f"the notice contains a placeholder in <angle brackets>: {text[:60]!r}"
        )
    return text


def main(argv: list[str] | None = None) -> int:
    """``python -m tunes.notices NAME`` prints a notice (for ``--attribution "$(...)"``), no name lists them."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        for name, text in NOTICES.items():
            print(f"{name}: {text}")
        return 0
    if len(args) != 1 or args[0] not in NOTICES:
        print(f"one of: {', '.join(NOTICES)}", file=sys.stderr)
        return 2
    print(NOTICES[args[0]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
