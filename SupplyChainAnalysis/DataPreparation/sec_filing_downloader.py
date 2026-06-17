import time
from datetime import timedelta

from typing import List, Dict
from sec_edgar_downloader._Downloader import Downloader



COMPANIES:Dict[str, List[str]] = {
    "0000866374" : ["10-K", "10-Q", "8-K"],
    "0000898293" : ["10-K", "10-Q", "8-K"]
}

COMPANY_NAME:str = "Izmir Institute of Technology"
EMAIL_ADDRESS:str = "bugrahanimal@std.iyte.edu.tr"



def downloader() -> None:
    dl = Downloader(company_name=COMPANY_NAME, email_address=EMAIL_ADDRESS)

    for company, filings in COMPANIES.items():
        print(f"Company: {company}")
        for filing in filings:
            print(f"    Filing: {filing} ", end="")
            dl.get(form=filing, ticker_or_cik=company)
            print("DONE")
        print()


def main():
    start:float = time.time()

    print("################################################################")
    print("SEC Filling Downloader".center(64))
    print("################################################################")
    print()

    print("Started with Configurations:")
    print(f"    CompanyName: {COMPANY_NAME}")
    print(f"    EmailAdress: {EMAIL_ADDRESS}")
    print("    Companies:")
    for company, filings in COMPANIES.items():
        print(f"       {company}: {', '.join(filings)}")
    print()

    downloader()
    
    end:float = time.time()
    elapsed = timedelta(seconds=end-start)

    print("################################################################")
    print("SEC Filling Downloader Completed".center(64))
    print(f"Time Elapsed: {elapsed}".center(64))
    print("################################################################")


if __name__ == "__main__":
    main()

