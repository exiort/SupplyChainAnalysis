from typing import List, Dict
from sec_edgar_downloader._Downloader import Downloader



def preprocess() -> Dict[str, List[str]]: 
    print("################################")
    print("          Companies")
    print("################################")
    
    companies:Dict[str, List[str]] = {}
    
    while True:
        print("Companies: ", end="")
        for cik, fillings in companies.items():
            print(f"{cik}:{fillings}", end=" ") 
        print()

        cik:str = input("Company CIK Number: ")
        
        if len(cik) == 0:
            print()
            break
       
        if cik.isnumeric():
            if cik not in companies:
                forms:List[str] = []
                while True:
                    form = input("Asked Filling: ")
                    
                    if len(form) == 0:
                        break
                
                    forms.append(form)
    
                companies[cik] = forms 

        print()

    return companies 


def downloader(companies:Dict[str, List[str]]) -> None:
    print("################################") 
    print("       SEC API MetaData")
    print("################################") 

    company_name = input("Company Name: ")
    email_address = input("Email Address: ")

    dl = Downloader(company_name=company_name, email_address=email_address)

    print()
    for item in companies.items():
        for form in item[1]:
            cik = item[0]
            print(f"Downloading Company:{cik} Fillling:{form}")
            dl.get(form=form, ticker_or_cik=cik)
            print("Completed", end="\n\n")


def main():
    print("################################")
    print("    SEC Filling Downloader")
    print("################################")
    print()

    companies:Dict[str, List[str]] = preprocess()
    downloader(companies)

    print("################################")
    print("SEC Filling Downloader Completed")
    print("################################")


if __name__ == "__main__":
    main()

