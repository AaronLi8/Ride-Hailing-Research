"""Fetch the monthly TLC parquet files and the zone lookup table.

Idempotent: skips any file already present and non-trivial in size, so it is
safe to re-run, and it works equally well if the files were placed in
data/raw/ by hand.

If the network is unavailable, writes data/raw/URLS.txt and exits non-zero
so the files can be fetched another way.
"""
import sys, urllib.request, urllib.error
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import config as C

MIN_BYTES = 100_000          # anything smaller is a truncated or error page


def targets():
    items = [(C.URL_TMPL.format(service=C.SERVICE, month=m),
              C.RAW / f"{C.SERVICE}_tripdata_{m}.parquet") for m in C.ALL_MONTHS]
    items.append((C.ZONE_LOOKUP_URL, C.RAW / "taxi_zone_lookup.csv"))
    return items


def fetch(url, dest):
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)
    return dest.stat().st_size


def main():
    C.RAW.mkdir(parents=True, exist_ok=True)
    have, got, failed = [], [], []

    for url, dest in targets():
        if dest.exists() and dest.stat().st_size > MIN_BYTES:
            have.append(dest.name)
            continue
        try:
            n = fetch(url, dest)
            got.append(f"{dest.name} ({n/1e6:.1f} MB)")
            print(f"  downloaded {dest.name}  {n/1e6:.1f} MB", flush=True)
        except Exception as e:
            failed.append((url, dest.name, type(e).__name__))
            print(f"  FAILED     {dest.name}  {type(e).__name__}", flush=True)

    print(f"\npresent already: {len(have)}   downloaded: {len(got)}   failed: {len(failed)}")

    if failed:
        urls = C.RAW / "URLS.txt"
        urls.write_text("\n".join(u for u, _, _ in failed) + "\n")
        print(f"\nCould not reach the TLC CDN. Wrote {len(failed)} URLs to:\n  {urls}")
        print("\nFetch them into data/raw/ by any means, then re-run this script "
              "(it skips what is already there). For example:")
        print(f"  cd {C.RAW} && xargs -n1 -P4 curl -LO < URLS.txt")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
