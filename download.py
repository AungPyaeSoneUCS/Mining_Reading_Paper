from pathlib import Path
import time
import urllib.error
import urllib.request

BASE_DIR = Path("papers")
DELAY_SECONDS = 1.5  # Polite pause between requests to avoid arXiv rate limiting
MAX_RETRIES = 3
TIMEOUT_SECONDS = 60

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; AcademicPaperDownloader/1.0)"
}

PAPERS = {
    "01_Data_Mining": [
        ("01_2021_IEEE_TKDE_Utility_Oriented_Pattern_Mining.pdf", "1805.10511"),
        ("02_2021_ACM_TKDD_Causal_Inference.pdf", "2002.02770"),
        ("03_2021_IEEE_TNNLS_Graph_Neural_Networks.pdf", "1901.00596"),
        ("04_2021_ACM_CSUR_Bias_and_Fairness_in_ML.pdf", "1908.09635"),
        ("05_2021_IEEE_Proc_Transfer_Learning.pdf", "1911.02685"),
        ("06_2022_IEEE_TKDE_Deep_Learning_Spatio_Temporal_Data_Mining.pdf", "1906.04928"),
        ("07_2023_IEEE_TKDE_Federated_Learning_Systems.pdf", "1907.09693"),
        ("08_2023_IEEE_TKDE_Graph_Anomaly_Detection_Deep_Learning.pdf", "2106.07178"),
        ("09_2024_IEEE_TNNLS_Deep_Neural_Networks_Tabular_Data.pdf", "2110.01889"),
        ("10_2024_IEEE_TPAMI_Self_Supervised_Learning_Time_Series.pdf", "2306.10125"),
    ],
    "02_Web_Mining": [
        ("01_2020_ACM_SIGIR_ColBERT_Passage_Search.pdf", "2004.12832"),
        ("02_2020_ACM_CSUR_Survey_of_Fake_News.pdf", "1812.00315"),
        ("03_2020_ACM_WWW_Heterogeneous_Graph_Transformer.pdf", "2003.01332"),
        ("04_2020_ACM_SIGIR_LightGCN_Recommendation.pdf", "2002.02126"),
        ("05_2021_ACM_CSUR_Deep_Learning_Text_Classification.pdf", "2004.03705"),
        ("06_2021_ACM_CSUR_Session_Based_Recommender_Systems.pdf", "1902.04864"),
        ("07_2022_IEEE_TKDE_Deep_Learning_Named_Entity_Recognition.pdf", "1812.09449"),
        ("08_2022_ACM_CSUR_Graph_Neural_Networks_Recommender_Systems.pdf", "2011.02260"),
        ("09_2023_IEEE_TKDE_Aspect_Based_Sentiment_Analysis.pdf", "2203.01054"),
        ("10_2024_IEEE_TKDE_Self_Supervised_Learning_Recommender_Systems.pdf", "2203.15876"),
    ],
}


def download_pdf(arxiv_id: str, dest: Path) -> bool:
    url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    temp_path = dest.with_suffix(".pdf.tmp")

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as resp:
                first_chunk = resp.read(65536)
                if not first_chunk.startswith(b"%PDF"):
                    raise ValueError("Server did not return a valid PDF (possible rate limit).")

                with temp_path.open("wb") as f:
                    f.write(first_chunk)
                    while chunk := resp.read(65536):
                        f.write(chunk)

            temp_path.replace(dest)
            return True

        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            if temp_path.exists():
                temp_path.unlink()
            if attempt < MAX_RETRIES:
                wait = attempt * 3
                print(f"    Retry {attempt}/{MAX_RETRIES - 1} in {wait}s ({exc})")
                time.sleep(wait)
            else:
                print(f"    FAILED after {MAX_RETRIES} attempts: {exc}")
                return False


def main() -> None:
    total = sum(len(items) for items in PAPERS.values())
    downloaded = 0
    skipped = 0
    failed = []
    index = 0

    for folder_name, items in PAPERS.items():
        folder_path = BASE_DIR / folder_name
        folder_path.mkdir(parents=True, exist_ok=True)
        print(f"\n=== {folder_path} ===")

        for filename, arxiv_id in items:
            index += 1
            dest = folder_path / filename

            if dest.exists() and dest.stat().st_size > 0:
                size_mb = dest.stat().st_size / (1024 * 1024)
                print(f"[{index:02d}/{total}] SKIP   {filename} ({size_mb:.2f} MB)")
                skipped += 1
                continue

            print(f"[{index:02d}/{total}] FETCH  {filename} (arXiv:{arxiv_id})")
            if download_pdf(arxiv_id, dest):
                size_mb = dest.stat().st_size / (1024 * 1024)
                print(f"           SAVED  ({size_mb:.2f} MB)")
                downloaded += 1
            else:
                failed.append((folder_name, filename, arxiv_id))

            time.sleep(DELAY_SECONDS)

    print("\n=== Summary ===")
    print(f"Downloaded: {downloaded} | Skipped: {skipped} | Failed: {len(failed)}")
    if failed:
        print("Re-run the script to retry failed files:")
        for folder, name, aid in failed:
            print(f"  - {folder}/{name} (https://arxiv.org/pdf/{aid}.pdf)")


if __name__ == "__main__":
    main()