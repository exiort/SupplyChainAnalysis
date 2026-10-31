import time
from datetime import timedelta

from pathlib import Path
from typing import List, Dict 

import sqlite3

from edgar.documents import ParserConfig, HTMLParser
from edgar.sgml import FilingSGML



FILINGS_BASE_PATH:str = ""    #"sec-edgar-filings"
SQLITE_PATH:str = ""          #"sec.db"



SQLITE_CONNECTION:sqlite3.Connection = sqlite3.connect(SQLITE_PATH)


def path_extractor() -> List[Dict[str, str]]:
    base = Path(FILINGS_BASE_PATH)

    filings_list:List[Dict[str, str]] = []

    for filing_path in sorted(
        base.glob("*/*/*/full-submission.txt"),
        key=lambda p: (
            int(p.parts[-4]), 
            p.parts[-3],
            int(p.parts[-2].split('-')[1]) + (1900 if int(p.parts[-2].split('-')[1]) >= 50 else 2000),
            p.parts[-2].split('-')[2]
        )   
    ):
        filing:Dict[str, str] = {}
        filing["cik"] = filing_path.parts[-4]
        filing["formtype"] = filing_path.parts[-3]
        filing["accession"] = filing_path.parts[-2]
        filing["filename"] = filing_path.parts[-1]
        filings_list.append(filing)
        
    if len(filings_list) == 0:
        raise Exception(f"Cannot find any filings at base path of {FILINGS_BASE_PATH}")

    return filings_list  


def sqlite_preparation() -> None:
    cursor:sqlite3.Cursor = SQLITE_CONNECTION.cursor()
    
    cursor.executescript("""
        CREATE TABLE IF NOT EXISTS filings (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,

            cik               TEXT NOT NULL,
            accession         TEXT NOT NULL,
            company           TEXT NOT NULL,
            sic               TEXT NOT NULL,

            form_type         TEXT NOT NULL,
            filed_date        TEXT NOT NULL,
            period            TEXT NOT NULL,

            state_of_inc      TEXT,
            fiscal_year_end   TEXT,
            file_path         TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS sections (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            filing_id   INTEGER NOT NULL,

            item_key    TEXT NOT NULL,
            text        TEXT NOT NULL
        );
    """)

    cursor.close()
    SQLITE_CONNECTION.commit()


def parser(filings:List[Dict[str, str]]) -> None:
    def extract_metadata(sgml:FilingSGML) -> Dict[str, str] | None: 
        header = sgml.header
        if not header.filers:
            return 
        
        if not isinstance(sgml.form, str) or not isinstance(header.filing_date, str) or not isinstance(header.period_of_report, str):
            return

        company_informations = header.filers[0].company_information
     
        return {
            "form_type": sgml.form,
            "filed_date": header.filing_date,
            "period": header.period_of_report,
            "company": company_informations.name,
            "cik": company_informations.cik,
            "sic": company_informations.sic,
            "state_of_inc": company_informations.state_of_incorporation,
            "fiscal_year_end": company_informations.fiscal_year_end
        }

    def extract_data(sgml:FilingSGML, doc_type:str) -> Dict[str, str]:
        document = sgml.attachments.get_by_index(0)
        if not document.document_type == doc_type:
            raise Exception(f"Document type does not match with type on filesystem: {document.document_type} - {doc_type}")

        sections:Dict[str, str] = {}
        
        if document.is_html():               
            if not isinstance(document.content, str):
                raise Exception("Internal Error: Document of type 'html' must be convertable to 'str'")
            document_parsed = HTMLParser(ParserConfig(form=document.document_type)).parse(document.content) 

            if doc_type == "10-K":
                part_1_item_1 = document_parsed.get_sec_section("part_i_item_1") #Business
                part_1_item_1a = document_parsed.get_sec_section("part_i_item_1a") #Risk Factors
                part_2_item_7 = document_parsed.get_sec_section("part_ii_item_7") #MD&A
                part_2_item_9b = document_parsed.get_sec_section("part_ii_item_9b") #Other Information

                if part_1_item_1 is not None:
                    sections["part_1_item_1"] = part_1_item_1
                if part_1_item_1a is not None:
                    sections["part_1_item_1a"] = part_1_item_1a
                if part_2_item_7 is not None:
                    sections["part_2_item_7"] = part_2_item_7
                if part_2_item_9b is not None:
                    sections["part_2_item_9b"] = part_2_item_9b
    
            elif doc_type == "10-Q":
                part_1_item_2 = document_parsed.get_sec_section("part_i_item_2") #MD&A
                part_2_item_1a = document_parsed.get_sec_section("part_ii_item_1a") #Risk Factors
                part_2_item_5 = document_parsed.get_sec_section("part_ii_item_5") #Other Information

                if part_1_item_2 is not None:
                    sections["part_1_item_2"] = part_1_item_2
                if part_2_item_1a is not None:
                    sections["part_2_item_1a"] = part_2_item_1a
                if part_2_item_5 is not None:
                    sections["part_2_item_5"] = part_2_item_5

            elif doc_type == "8-K":
                item_101 = document_parsed.get_sec_section("item_101") #Entry into a Material Definitive Agreement
                item_102 = document_parsed.get_sec_section("item_102") #Termination of a Material Definitive Agreement
                item_103 = document_parsed.get_sec_section("item_103") #Bankruptcy or Receivership
                item_205 = document_parsed.get_sec_section("item_205") #Costs Associated with Exit or Disposal Activities
                item_801 = document_parsed.get_sec_section("item_801") #Other Events
            
                if item_101 is not None:
                    sections["item_101"] = item_101
                if item_102 is not None:
                    sections["item_102"] = item_102
                if item_103 is not None:
                    sections["item_103"] = item_103
                if item_205 is not None:
                    sections["item_205"] = item_205
                if item_801 is not None:
                    sections["item_801"] = item_801

        
        press_releases = [file for file in sgml.attachments if file.document_type.startswith("EX-99")]

        for press_release in press_releases:
            text = press_release.text()
            if isinstance(text, str):
                sections[press_release.document_type] = text 

        return sections

    cursor:sqlite3.Cursor = SQLITE_CONNECTION.cursor()
   
    number_of_filings:int = len(filings) 
    print(f"Found {number_of_filings} Filing(s)")
    print()
    print()
    
    for idx, filing in enumerate(filings):
        file_path = f"{FILINGS_BASE_PATH}/{filing["cik"]}/{filing["formtype"]}/{filing["accession"]}/{filing["filename"]}"
        print("----------------------------------------------------------------")
        print(f"{idx + 1}/{number_of_filings} Filing: {file_path}")
        print()

        sgml = FilingSGML.from_source(file_path)
     
        metadata:Dict[str, str]|None = extract_metadata(sgml)
    
        if metadata is None:
            print("Filing has no metadata. SKIPPING")
            print("________________________________________________________________")
            print()
            print()
            continue
        
        print("Metadata:")
        print(f"    form_type: {metadata["form_type"]}")
        print(f"    filed_date: {metadata["filed_date"]}")
        print(f"    period: {metadata["period"]}")
        print(f"    company: {metadata["company"]}")
        print(f"    cik: {metadata["cik"]}")
        print(f"    sic: {metadata["sic"]}")
        print(f"    state_of_inc: {metadata["state_of_inc"]}")
        print(f"    fiscal_year_end : {metadata["fiscal_year_end"]}")
        print()


        data:Dict[str, str] = extract_data(sgml, filing["formtype"])
        
        print("Extracted Sections:")
        for doc_type in data.keys():
            print(f"    {doc_type}")
        print()

        cursor.execute("""
            INSERT INTO filings (
                cik,
                accession,
                company,
                sic,
            
                form_type,
                filed_date,
                period,

                state_of_inc,
                fiscal_year_end,
                file_path
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """,
            (
                metadata["cik"],
                filing["accession"],
                metadata["company"],
                metadata["sic"],
            
                metadata["form_type"],
                metadata["filed_date"],
                metadata["period"],

                metadata["state_of_inc"],
                metadata["fiscal_year_end"],
                file_path
            )
        )

        filing_id = cursor.lastrowid
   
        for item_key, text in data.items():
            cursor.execute("""
                INSERT INTO sections (
                    filing_id,
                    item_key,
                    text
                )
                VALUES (?, ?, ?);
            """,
                (
                    filing_id,
                    item_key,
                    text
                )
            )
        
        SQLITE_CONNECTION.commit()

        print("________________________________________________________________")
        print()
        print()

    cursor.close()
    SQLITE_CONNECTION.close()


def main() -> None:
    start:float = time.time()
    print("################################################################")
    print("SEC Filing Parser".center(64))
    print("################################################################")
    print()

    print("Started with Configurations:")
    print(f"    FilingsBasePath: {FILINGS_BASE_PATH}")
    print(f"    SQLitePath: {SQLITE_PATH}")
    print()

    filings = path_extractor()
    sqlite_preparation()
    parser(filings)

    end:float = time.time()
    elapsed:timedelta = timedelta(seconds=end-start)
    
    print("################################################################")
    print("SEC Filing Parser COMPLETED".center(64))
    print(f"Time Elapsed: {elapsed}".center(64))
    print("################################################################")


if __name__ == "__main__":
    main()

