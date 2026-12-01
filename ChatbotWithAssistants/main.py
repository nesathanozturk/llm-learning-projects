import json

from dotenv import load_dotenv
from flask import Flask, request, jsonify
from openai import OpenAI
from waitress import serve

import custom_functions
from assistant_instructions import assistant_instructions

load_dotenv()

# Cheapest model; "minimal" reasoning keeps answers fast and cheap
MODEL = "gpt-5-nano"

# Create Flask app
app = Flask(__name__)

# Initialize OpenAI client (reads OPENAI_API_KEY from .env)
client = OpenAI()

# Create or load the knowledge base built from knowledge.docx
vector_store_id = custom_functions.create_knowledge_base(client)

# Tools the bot can use: search knowledge.docx + save a lead to Airtable
tools = [
    # file_search: built-in OpenAI tool that searches the files in these vector stores
    {"type": "file_search", "vector_store_ids": [vector_store_id]},
    *custom_functions.TOOLS,
]


# Start a new chat. OpenAI keeps the message history of this "conversation" for us,
# so we only send its ID back (still called thread_id so the Voiceflow template keeps working)
# @app.route(url, methods): runs this function when that URL is called
@app.route('/start', methods=['GET'])
def start_conversation():
  print("Starting a new conversation...")
  conversation = client.conversations.create()
  print(f"New conversation created with ID: {conversation.id}")
  return jsonify({"thread_id": conversation.id})


# Generate response
@app.route('/chat', methods=['POST'])
def chat():
  data = request.json
  thread_id = data.get('thread_id')
  user_input = data.get('message', '')

  if not thread_id:
    print("Error: Missing thread_id")
    return jsonify({"error": "Missing thread_id"}), 400

  print(f"Received message: {user_input} for thread ID: {thread_id}")

  # Send the user's message; the bot's reply is added to the same conversation
  # reasoning: how long the model thinks (minimal = cheapest)
  # conversation: which chat this message belongs to (OpenAI keeps the history)
  # instructions: the bot's system prompt; tools: what it may use; input: the user's message
  response = client.responses.create(model=MODEL,
                                     reasoning={"effort": "minimal"},
                                     conversation=thread_id,
                                     instructions=assistant_instructions,
                                     tools=tools,
                                     input=user_input)

  # If the bot wants to save a lead, it returns a "function_call" instead of text.
  # We run create_lead, send the result back, and repeat until we get a normal answer.
  while True:
    function_calls = [item for item in response.output if item.type == "function_call"]
    if not function_calls:
      break

    tool_outputs = []
    for call in function_calls:
      if call.name == "create_lead":
        arguments = json.loads(call.arguments)
        output = custom_functions.create_lead(arguments.get('name', ''),
                                              arguments.get('company_name', ''),
                                              arguments.get('phone', ''),
                                              arguments.get('email', ''))
        tool_outputs.append({"type": "function_call_output",
                             # call_id links our result to the model's request
                             "call_id": call.call_id,
                             "output": json.dumps(output)})

    response = client.responses.create(model=MODEL,
                                       reasoning={"effort": "minimal"},
                                       conversation=thread_id,
                                       instructions=assistant_instructions,
                                       tools=tools,
                                       input=tool_outputs)

  # output_text = the bot's final text answer
  print(f"Assistant response: {response.output_text}")
  return jsonify({"response": response.output_text})


if __name__ == '__main__':
    # host='0.0.0.0': reachable from other machines too (needed on a server); port: 8080
    serve(app, host='0.0.0.0', port=8080)
