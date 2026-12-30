#!/usr/bin/env bash
# The private library (29 December 2026): the user's own books and documents, in a PRIVATE repository of GitHub, read
# there by the same code as every other source. This repository is public: a book under copyright never enters it, not
# even encrypted, and neither do the results of reading it (a public repository's artifacts can be downloaded by anyone).
#
#   bash scripts/private_library.sh crea                          the private repository, once
#   bash scripts/private_library.sh chiave                        its OpenRouter key, once (only to read, not to try)
#   bash scripts/private_library.sh aggiungi /path/to/book.pdf    a book (PDF, EPUB, Word, HTML, text; up to 2 GB)
#   bash scripts/private_library.sh elenco                        the books it holds
#   bash scripts/private_library.sh togli book.pdf                a book out of it
#   bash scripts/private_library.sh prova "acute cholecystitis"   what the books and the sources give: no cost
#   bash scripts/private_library.sh leggi "acute cholecystitis" 2 the reading, at most that many USD (never over 5)
#   bash scripts/private_library.sh libro harrison 3 1            a book read whole, once: 3 texts, at most 1 USD
#
# Needs only the gh command, logged in. The books are the files of the release "libri" of the private repository.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
repo="${MELAMPO_SOURCES:-$(gh api user -q .login)/Melampo-sources}"

private() {
  local seen
  seen="$(gh repo view "$repo" --json visibility -q .visibility 2>/dev/null || true)"
  if [ "$seen" != "PRIVATE" ]; then
    echo "$repo: ${seen:-non esiste}. I libri vanno solo in un repository privato: mi fermo." >&2
    exit 1
  fi
}

case "${1:-}" in
  crea)
    gh repo view "$repo" >/dev/null 2>&1 || gh repo create "$repo" --private --add-readme \
      --description "Libri e documenti personali letti da Melampo (privato)"
    private
    file=".github/workflows/libreria.yml"
    sha="$(gh api "repos/$repo/contents/$file" -q .sha 2>/dev/null || true)"
    case "$sha" in *[!0-9a-f]*) sha="" ;; esac
    gh api -X PUT "repos/$repo/contents/$file" -f message="The workflow of the private library" \
      -f content="$(base64 < "$here/data/reference/private_library/libreria.yml" | tr -d '\n')" \
      ${sha:+-f sha="$sha"} >/dev/null
    gh release view libri --repo "$repo" >/dev/null 2>&1 || gh release create libri --repo "$repo" --title "Libri" \
      --notes "Libri e documenti personali: privati."
    echo "pronto: $repo (privato)"
    ;;
  chiave)
    private
    echo "Incolla la chiave di OpenRouter e premi Invio:"
    gh secret set OPENROUTER_API_KEY --repo "$repo"
    ;;
  aggiungi)
    private
    [ -f "${2:-}" ] || { echo "file non trovato: ${2:-(manca)}" >&2; exit 1; }
    case "$(printf %s "$2" | tr 'A-Z' 'a-z')" in
      *.pdf | *.epub | *.docx | *.html | *.htm | *.md | *.txt | *.yml) ;;
      *) echo "formato non letto: $2" >&2; exit 1 ;;
    esac
    gh release upload libri "$2" --repo "$repo" --clobber
    echo "aggiunto: $(basename "$2")"
    ;;
  elenco)
    private
    gh release view libri --repo "$repo" --json assets -q '.assets[] | "\(.name)\t\(.size / 1048576 | floor) MB"'
    ;;
  togli)
    private
    gh release delete-asset libri "${2:?quale file}" --repo "$repo" --yes
    ;;
  prova)
    private
    gh workflow run libreria.yml --repo "$repo" -f mode=prova -f diseases="${2:?quale malattia}"
    echo "partita. Tra qualche minuto: gh run list --repo $repo --limit 1"
    ;;
  leggi)
    private
    budget="${3:-2}"
    awk -v b="$budget" 'BEGIN{exit !(b+0 > 0 && b+0 <= 5)}' || { echo "budget: da 0 a 5 USD" >&2; exit 1; }
    gh workflow run libreria.yml --repo "$repo" -f mode=leggi -f diseases="${2:?quale malattia}" -f budget="$budget"
    echo "partita. Tra qualche minuto: gh run list --repo $repo --limit 1"
    ;;
  libro)
    private
    budget="${4:-1}"
    awk -v b="$budget" 'BEGIN{exit !(b+0 > 0 && b+0 <= 5)}' || { echo "budget: da 0 a 5 USD" >&2; exit 1; }
    gh workflow run libreria.yml --repo "$repo" -f mode=libro -f book="${2:?quale libro}" -f texts="${3:-3}" -f budget="$budget"
    echo "partita. Tra qualche minuto: gh run list --repo $repo --limit 1"
    ;;
  *)
    sed -n '6,14p' "$0" | sed 's/^# *//'
    exit 1
    ;;
esac
