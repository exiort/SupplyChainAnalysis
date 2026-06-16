from pathlib import Path
from typing import List, Dict, Tuple 

import sqlite3

from edgar.documents import ParserConfig, HTMLParser
from edgar.sgml import FilingSGML



def ask_paths() -> Tuple[str, str]:
    print("**************************************************")
    print("              SEC Filings Parser")
    print("**************************************************")
    print()

    base_path = input("SEC Filings Base Path: ")
    db_path = input("Output DB Path: ")
    
    if base_path[-1] == "/":
        base_path = base_path[:-1]
    
    if not db_path[-3:] == ".db":
        raise Exception(f"Output DB Path must be valid SQLite file (.db). Not {db_path[:-3]}")

    return base_path, db_path


def path_extractor(base_path:str) -> List[Dict[str, str]]:
    print(f"Starting Search for SEC Filings at {base_path}")
    base = Path(base_path)

    filings_list:List[Dict[str, str]] = []

    for filing_path in sorted(base.glob("*/*/*/full-submission.txt")):
        filing:Dict[str, str] = {}
        filing["cik"] = filing_path.parts[-4]
        filing["formtype"] = filing_path.parts[-3]
        filing["accession"] = filing_path.parts[-2]
        filing["filename"] = filing_path.parts[-1]
        filings_list.append(filing)
        
    if len(filings_list) == 0:
        raise Exception(f"Cannot find any filings at base path of {base_path}")

    
    print(f"Found {len(filings_list)} SEC Filing(s)")
    print()

    return filings_list  


def sqlite_preparation(db_path: str) -> sqlite3.Connection:
    print(f"Starting Preparation of SQLite Database at {db_path}")
        
    connection:sqlite3.Connection = sqlite3.connect(db_path) 
    cursor:sqlite3.Cursor = connection.cursor()
    
    cursor.executescript("""
        CREATE TABLE IF NOT EXISTS filings (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,

            cik               TEXT NOT NULL,
            accession         TEXT NOT NULL,
            company           TEXT,
            sic               TEXT,

            form_type         TEXT NOT NULL,
            filed_date        TEXT,
            period            TEXT,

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

    connection.commit()
    cursor.close()
    
    print(f"DB {db_path} created with Tables 'filings' and 'sections'")
    print()

    return connection


def parser(base_path:str, filings:List[Dict[str, str]], connection:sqlite3.Connection):
    def extract_metadata(sgml:FilingSGML) -> Dict[str, str]: 
        header = sgml.header
        company_informations = header.filers[0].company_information
      
        assert isinstance(sgml.form, str)
        return {
            "form_type": sgml.form,
            "filed_date": str(header.filing_date or ""),
            "period": str(header.period_of_report or ""),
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

        
        assert isinstance(document.content, str)
        document_parsed = HTMLParser(ParserConfig(form=document.document_type)).parse(document.content) 
        
        print("    Founded Sections: ")
        for _, section in document_parsed.sections.items():
            print(f"                    item: {section.name}, confidence: {section.confidence}, method: {section.detection_method}")

        sections:Dict[str, str] = {}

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

    cursor:sqlite3.Cursor = connection.cursor()
    
    print("Starting Parsing Files...")
    print()
    print("-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+")
    print()

    for filing in filings:
        file_path = f"{base_path}/{filing["cik"]}/{filing["formtype"]}/{filing["accession"]}/{filing["filename"]}"
        print(f"File: {file_path} started parsing...")
        sgml = FilingSGML.from_source(file_path)
     
        metadata:Dict[str, str] = extract_metadata(sgml)

        print(f"    CompanyMetadata: form_type:{metadata["form_type"]}, company:{metadata["company"]}, cik:{metadata["cik"]}, sic:{metadata["sic"]}")
        print(f"                     filed_date:{metadata["filed_date"]}, period:{metadata["period"]}, state_of_inc:{metadata["state_of_inc"]}, fiscal_year_end:{metadata["fiscal_year_end"]}")
        
        data:Dict[str, str] = extract_data(sgml, filing["formtype"])
    
        print("    Extracted Sections:")
        for key in data.keys():
            print(f"                       item: {key}")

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
        assert filing_id is not None
   
        section_ids = []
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
            section_id = cursor.lastrowid
            assert section_id is not None
            section_ids.append(section_id)
    
        connection.commit()
        print(f"Added Database with filing_id:{filing_id} and section id(s):{section_ids}")
        print()
        print("-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+")
        print()

    cursor.close()
    connection.close()

    print("SEC Filings Parser DONE!")


def main() -> None:
    base_path, db_path = ask_paths()
    filings = path_extractor(base_path)
    connection = sqlite_preparation(db_path)
    parser(base_path, filings, connection)


if __name__ == "__main__":
    main()




