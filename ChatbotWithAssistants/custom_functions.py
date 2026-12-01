import json
import os

import requests
from dotenv import load_dotenv

load_dotenv()

AIRTABLE_API_KEY = os.getenv("AIRTABLE_API_KEY")
AIRTABLE_BASE_ID = os.getenv("AIRTABLE_BASE_ID")

# Saves the knowledge base ID so the file isn't uploaded again on every start
KNOWLEDGE_BASE_FILE = "knowledge_base.json"

# Describes the create_lead function to the model: what it does and which fields it needs.
# The model never runs it itself; it only asks us to, and main.py does the actual call.
TOOLS = [
    {
        # type: "function" = our own code (not a built-in OpenAI tool)
        "type": "function",
        "name": "create_lead",
        # description: tells the model when to use this function
        "description": "Capture lead details and save to Airtable.",
        # parameters: the inputs the model must fill in (JSON Schema format)
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Name of the lead."},
                "phone": {"type": "string", "description": "Phone number of the lead."},
                "email": {"type": "string", "description": "Email of the lead."},
                "company_name": {"type": "string", "description": "CompanyName of the lead."},
            },
            # required: fields the model must collect before calling it (phone is optional)
            "required": ["name", "email", "company_name"],
        },
    }
]


# Add lead to Airtable (a "Leads" table in your own Airtable base)
def create_lead(name="", company_name="", phone="", email=""):
  url = f"https://api.airtable.com/v0/{AIRTABLE_BASE_ID}/Leads"
  headers = {
      "Authorization": "Bearer " + str(AIRTABLE_API_KEY),
      "Content-Type": "application/json"
  }
  data = {
      "records": [{
          "fields": {
              "Name": name,
              "Phone": phone,
              "Email": email,
              "CompanyName": company_name,
          }
      }]
  }
  # headers: the API key for login; json: the record to add
  response = requests.post(url, headers=headers, json=data)
  if response.status_code == 200:
    print("Lead created successfully.")
    return response.json()
  else:
    print(f"Failed to create lead: {response.text}")
    # Tell the model it failed, so it can let the user know
    return {"error": "Lead could not be saved."}


# Create or load the knowledge base (vector store) that the bot searches for answers
def create_knowledge_base(client):
  # If we created it before, just reuse its ID
  if os.path.exists(KNOWLEDGE_BASE_FILE):
    with open(KNOWLEDGE_BASE_FILE, 'r') as file:
      print("Loaded existing knowledge base ID.")
      return json.load(file)['vector_store_id']

  # Otherwise upload knowledge.docx; OpenAI splits it into pieces so it can be searched.
  # Vector store = OpenAI's searchable storage for our files; name is just a label
  vector_store = client.vector_stores.create(name="Knowledge Base")
  # upload_and_poll waits until the file is ready to be used
  with open("knowledge.docx", "rb") as f:
    client.vector_stores.files.upload_and_poll(vector_store_id=vector_store.id, file=f)

  with open(KNOWLEDGE_BASE_FILE, 'w') as file:
    json.dump({'vector_store_id': vector_store.id}, file)
    print("Created a new knowledge base and saved the ID.")

  return vector_store.id
