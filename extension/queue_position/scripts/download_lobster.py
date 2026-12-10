import os
import sys
import requests
import argparse
from bs4 import BeautifulSoup

def login_lobster(email, password):
    print("Logging into php.lobsterdata.com...")
    session = requests.Session()
    session.get("https://php.lobsterdata.com/SignIn.php")
    login_url = "https://php.lobsterdata.com/login.php"
    payload = {"login": email, "pwd": password, "sign in": "sign in"}
    response = session.post(login_url, data=payload)
    if "SignIn.php" in response.url or response.status_code != 200:
        print("Error: Login failed. LOBSTER returned Status 401 (Unauthorized).")
        print("Please double check LOBSTER_USER and LOBSTER_PWD.")
        sys.exit(1)
    print("Login successful.")
    return session

def list_archive(session):
    print("Fetching archive list from php.lobsterdata.com...")
    url = "https://php.lobsterdata.com/data_archive.php"
    response = session.get(url)
    soup = BeautifulSoup(response.text, "html.parser")
    tables = soup.find_all("table")
    if not tables:
        print("No tables found in data_archive.php. Your session might have expired.")
        return []
    datasets = []
    for row in tables[0].find_all("tr")[1:]:
        cols = row.find_all("td")
        if len(cols) < 5:
            continue
        symbol = cols[0].text.strip()
        if len(cols) >= 6:
            start_date, end_date, level, size_str = cols[2].text.strip(), cols[3].text.strip(), cols[4].text.strip(), cols[5].text.strip()
        else:
            start_date, end_date, level, size_str = cols[1].text.strip(), cols[2].text.strip(), cols[3].text.strip(), cols[4].text.strip()
        download_link = None
        for a in row.find_all("a", href=True):
            if "download.php" in a["href"]:
                download_link = a["href"]
                if not download_link.startswith("http"):
                    download_link = "https://php.lobsterdata.com/" + download_link.lstrip("/")
                break
        if download_link:
            dataset_id = "unknown"
            if "id=" in download_link:
                parts = download_link.split("id=")
                if len(parts) > 1:
                    dataset_id = parts[1].split("&")[0]
            datasets.append({
                "id": dataset_id, "symbol": symbol, "start_date": start_date,
                "end_date": end_date, "level": level, "size": size_str, "url": download_link,
            })
    return datasets

def delete_archive(session, archive_id):
    url = "https://php.lobsterdata.com/delete.php"
    print(f"Sending delete request for Archive ID {archive_id} to LOBSTER...")
    response = session.post(url, data={"delete[]": [str(archive_id)]})
    if response.status_code == 200:
        remaining = list_archive(session)
        if not any(d["id"] == str(archive_id) for d in remaining):
            print(f"Successfully deleted Archive ID {archive_id} from your LOBSTER account.")
            return True
        print(f"Error: Archive ID {archive_id} is still present in your account archive.")
        return False
    print(f"Error: Server returned status code {response.status_code} during deletion.")
    return False

def download_file(session, download_url, output_path):
    print(f"Starting chunked stream download from {download_url}...")
    response = session.get(download_url, stream=True, timeout=None)
    if response.status_code != 200:
        print(f"Error: Server returned status code {response.status_code}")
        return False
    total_size = int(response.headers.get("content-length", 0))
    downloaded = 0
    with open(output_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    mb_d, mb_t = downloaded / (1024 * 1024), total_size / (1024 * 1024)
                    sys.stdout.write(f"\rProgress: {mb_d:.1f} MB / {mb_t:.1f} MB ({100.0 * downloaded / total_size:.1f}%)")
                    sys.stdout.flush()
    print("\nDownload complete.")
    return True

def main():
    parser = argparse.ArgumentParser(description="Download and manage archives on php.lobsterdata.com")
    parser.add_argument("--list", action="store_true", help="List available archives and exit")
    parser.add_argument("--id", help="Database archive ID to download")
    parser.add_argument("--output", help="Destination file path (e.g. data/AAPL.7z)")
    parser.add_argument("--delete", help="Database archive ID to delete from your LOBSTER account")
    parser.add_argument("--delete-level", help="Delete all archives matching this level (e.g. 10) from your LOBSTER account")
    parser.add_argument("--extract", action="store_true", help="Extract the downloaded archive automatically")
    args = parser.parse_args()
    email = os.getenv("LOBSTER_USER")
    password = os.getenv("LOBSTER_PWD")
    if not email or not password:
        print("Error: LOBSTER_USER and LOBSTER_PWD environment variables must be set.")
        sys.exit(1)
    session = login_lobster(email, password)
    if args.delete:
        if not delete_archive(session, args.delete):
            sys.exit(1)
        return
    datasets = list_archive(session)
    if args.delete_level:
        targets = [d for d in datasets if str(d["level"]) == str(args.delete_level)]
        print(f"Found {len(targets)} level-{args.delete_level} archives to delete.")
        for d in targets:
            delete_archive(session, d["id"])
        return
    if args.list:
        print("\nAvailable Archives in your LOBSTER account:")
        print(f"{'ID':<10} | {'Symbol':<10} | {'Start Date':<12} | {'End Date':<12} | {'Levels':<8} | {'File Size (KB)':<12}")
        print("-" * 75)
        for d in datasets:
            print(f"{d['id']:<10} | {d['symbol']:<10} | {d['start_date']:<12} | {d['end_date']:<12} | {d['level']:<8} | {d['size']:<12}")
        return
    if args.id:
        target = next((d for d in datasets if d["id"] == args.id), None)
        if not target:
            print(f"Error: Archive ID '{args.id}' not found in your account.")
            sys.exit(1)
        output_path = args.output or f"data/{target['symbol']}_{target['start_date']}_{target['end_date']}_{target['level']}.7z"
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        if not download_file(session, target["url"], output_path):
            sys.exit(1)
        if args.extract:
            extract_dir = os.path.splitext(output_path)[0]
            os.makedirs(extract_dir, exist_ok=True)
            if output_path.endswith(".7z"):
                import py7zr
                with py7zr.SevenZipFile(output_path, mode="r") as archive:
                    archive.extractall(path=extract_dir)
                print(f"Extraction successful: {extract_dir}")
            elif output_path.endswith(".zip"):
                import zipfile
                with zipfile.ZipFile(output_path, "r") as archive:
                    archive.extractall(path=extract_dir)
                print(f"Extraction successful: {extract_dir}")
    else:
        print("Error: Please specify --id, --list, --delete, or --delete-level.")

if __name__ == "__main__":
    main()
