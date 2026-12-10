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

def submit_request(session, symbol, start_date, end_date, level):
    url = "https://php.lobsterdata.com/requestdata.php"
    response = session.get(url)
    soup = BeautifulSoup(response.text, "html.parser")
    target_form = None
    for form in soup.find_all("form"):
        if "addtask.php" in form.get("action", ""):
            target_form = form
            break
    if not target_form:
        print("Error: Could not locate the addtask.php request form in requestdata.php.")
        return False
    payload = {}
    for inp in target_form.find_all(["input", "select"]):
        name = inp.get("name")
        if name:
            payload[name] = inp.get("value", "")
    payload["stock1"] = symbol
    payload["startdate1"] = start_date
    payload["enddate1"] = end_date
    payload["level1"] = str(level)
    payload["preopen1"] = "1"
    submit_url = "https://php.lobsterdata.com/addtask.php"
    headers = {"x-requested-with": "XMLHttpRequest"}
    print(f"Submitting request for {symbol} ({start_date} to {end_date}, Level {level})...")
    submit_response = session.post(submit_url, data=payload, headers=headers)
    if submit_response.status_code == 200:
        print(f"Request for {symbol} submitted successfully.")
        return True
    print(f"Error submitting request for {symbol}: Status {submit_response.status_code}")
    print("Server response:", submit_response.text[:200])
    return False

def main():
    parser = argparse.ArgumentParser(description="Submit new data requests to php.lobsterdata.com")
    parser.add_argument("symbols", nargs="+", help="One or more ticker symbols")
    parser.add_argument("--start-date", default="2026-03-01", help="Start date YYYY-MM-DD (default: 2026-03-01)")
    parser.add_argument("--end-date", default="2026-07-01", help="End date YYYY-MM-DD (default: 2026-07-01)")
    parser.add_argument("--level", type=int, default=10, help="Order book levels (default: 10)")
    args = parser.parse_args()
    email = os.getenv("LOBSTER_USER")
    password = os.getenv("LOBSTER_PWD")
    if not email or not password:
        print("Error: LOBSTER_USER and LOBSTER_PWD environment variables must be set.")
        sys.exit(1)
    session = login_lobster(email, password)
    success_count = sum(
        1 for symbol in args.symbols
        if submit_request(session, symbol.upper().strip(), args.start_date, args.end_date, args.level)
    )
    print(f"\nFinished. Successfully submitted {success_count} / {len(args.symbols)} requests.")
    print("Check progress and download with: python3 download_lobster.py --list")

if __name__ == "__main__":
    main()
