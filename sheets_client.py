# sheets_client.py
import os, json
import gspread
from dotenv import load_dotenv

load_dotenv()

SA_FILE = os.getenv("GOOGLE_SA_FILE", "lexical-pattern-472810-m5-47208c71e7b8.json")
SHEET_NAME = os.getenv("SHEET_NAME", "chatbot-qadb")
WORKSHEET = os.getenv("SHEET_DOCS_WORKSHEET", "docs")

def get_sheet():
    gc = gspread.service_account(filename=SA_FILE)
    sh = gc.open(SHEET_NAME)
    ws = sh.worksheet(WORKSHEET)
    return ws

def read_all_docs():
    ws = get_sheet()
    rows = ws.get_all_records()
    # rows is list of dicts keyed by header
    return rows

def append_doc(row_dict):
    ws = get_sheet()
    # ensure order matches header
    header = ws.row_values(1)
    row = [row_dict.get(h,"") for h in header]
    ws.append_row(row)
