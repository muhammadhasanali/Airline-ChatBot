from openai import OpenAI
from dotenv import load_dotenv
import os
import gradio as gr
import json
import sqlite3
import re
import hashlib
import math
from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

DB = "airlineDB.db"
POLICY_PDF = "airline_policies.pdf"
CHROMA_DIR = "chroma_db"
CHROMA_COLLECTION = "airline_policy_rag_v3"
VECTOR_DIMENSION = 384
RAG_CHUNK_SIZE = 260
RAG_CHUNK_OVERLAP = 30
POLICY_KEYWORDS = {
    "baggage", "bag", "carry", "kg", "extra",
    "cancel", "cancelled", "cancellation",
    "refund", "reschedule", "fee",
    "delivery", "parcel", "fragile", "liquid", "hazardous",
    "customer", "details", "name", "address", "contact",
    "policy", "policies"
}

def get_available_destinations(table_name):
    conn = sqlite3.connect(DB)
    cursor = conn.cursor()
    cursor.execute(f"select city from {table_name} order by city")
    destinations = [row[0] for row in cursor.fetchall()]
    conn.close()
    return destinations


def format_destinations(destinations):
    return ", ".join(destinations)


def normalize_token(token):
    if token.startswith("cancel"):
        return "cancel"
    if token.startswith("refund"):
        return "refund"
    if token.startswith("reschedul"):
        return "reschedule"
    if token.startswith("deliver"):
        return "delivery"
    if token.startswith("bag"):
        return "baggage"
    return token


def tokenize(text):
    return [normalize_token(token) for token in re.findall(r"[a-z0-9]+", text.lower())]


def is_policy_question(question):
    return bool(set(tokenize(question)).intersection(POLICY_KEYWORDS))


class SimpleHashEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [self._embed_text(text) for text in texts]

    def embed_query(self, text):
        return self._embed_text(text)

    def _embed_text(self, text):
        vector = [0.0] * VECTOR_DIMENSION

        for token in tokenize(text):
            digest = hashlib.md5(token.encode("utf-8")).hexdigest()
            index = int(digest[:8], 16) % VECTOR_DIMENSION
            sign = 1 if int(digest[8:10], 16) % 2 == 0 else -1
            vector[index] += sign

        length = math.sqrt(sum(value * value for value in vector))
        if length == 0:
            return vector

        return [value / length for value in vector]


def load_policy_documents():
    if not os.path.exists(POLICY_PDF):
        return []

    loader = PyPDFLoader(POLICY_PDF)
    return loader.load()


def split_policy_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=RAG_CHUNK_SIZE,
        chunk_overlap=RAG_CHUNK_OVERLAP
    )
    return splitter.split_documents(documents)


def build_vector_store():
    embeddings = SimpleHashEmbeddings()
    vector_store = Chroma(
        collection_name=CHROMA_COLLECTION,
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings
    )
    if vector_store._collection.count() > 0:
        return vector_store

    documents = load_policy_documents()
    chunks = split_policy_documents(documents)
    if not chunks:
        return None

    vector_store.add_documents(chunks)
    return vector_store


def retrieve_policy_context(question, max_chunks=2):
    if not is_policy_question(question):
        return "No relevant airline policy found."

    vector_store = build_vector_store()
    if vector_store is None:
        return "No airline policy PDF found."

    search_results = vector_store.similarity_search_with_score(question, k=max_chunks * 3)
    if not search_results:
        return "No relevant airline policy found."

    best_score = search_results[0][1]
    selected_chunks = []
    for document, score in search_results:
        if len(selected_chunks) >= max_chunks:
            break
        if score > best_score * 1.05:
            continue
        page_number = document.metadata.get("page", 0) + 1
        selected_chunks.append(
            f"[Source: {POLICY_PDF}, page {page_number}, distance {score:.2f}]\n{document.page_content}"
        )

    if not selected_chunks:
        return "No relevant airline policy found."

    return "\n\n".join(selected_chunks)


def clean_response_text(text):
    if not text:
        return text

    replacements = {
        "\u202f": " ",
        "\u00a0": " ",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
    }
    for old_value, new_value in replacements.items():
        text = text.replace(old_value, new_value)
    return text


def get_city_price(table_name, destination):
    conn = sqlite3.connect(DB)
    cursor = conn.cursor()
    cursor.execute(f"select city, price from {table_name} where city = ? collate nocase", (destination,))
    result = cursor.fetchone()
    conn.close()
    return result


def is_valid_customer_detail(customer_detail):
    if not customer_detail or not isinstance(customer_detail, str):
        return False

    detail = customer_detail.strip().lower()
    blocked_phrases = [
        "please provide",
        "customer detail",
        "customer details",
        "name address",
        "name, address",
        "your name",
        "contact number",
        "phone number",
        "dummy",
        "placeholder",
        "unknown",
        "not provided",
        "n/a",
        "na",
        "test user",
        "john doe",
    ]

    if len(detail) < 15 or any(phrase in detail for phrase in blocked_phrases):
        return False

    has_digit = any(char.isdigit() for char in detail)
    return has_digit


def get_destination_price(destination):
    available_destinations = get_available_destinations("ticket_prices")
    if not destination or destination.strip().lower() in ["list", "destinations", "available", "all"]:
        return f"Available ticket destinations are: {format_destinations(available_destinations)}."

    result = get_city_price("ticket_prices", destination.strip())
    if not result:
        return (
            f"Sorry, ticket service is not available for {destination}. "
            f"Available ticket destinations are: {format_destinations(available_destinations)}."
        )

    city, price = result
    return f"Your ticket price for {city} is Rs.{price}."


def get_delivery_prices(destination):
    available_destinations = get_available_destinations("delivery_prices")
    if not destination or destination.strip().lower() in ["list", "destinations", "available", "all"]:
        return f"Available delivery destinations are: {format_destinations(available_destinations)}."

    result = get_city_price("delivery_prices", destination.strip())
    if not result:
        return (
            f"Sorry, parcel delivery is not available for {destination}. "
            f"Available delivery destinations are: {format_destinations(available_destinations)}."
        )

    city, price = result
    return f"Your parcel delivery price for {city} is Rs.{price}."

def ticket_order(customer_detail, destination, price=None):
    available_destinations = get_available_destinations("ticket_prices")
    if not is_valid_customer_detail(customer_detail):
        return (
            "I cannot book the ticket without real customer details. "
            "Please provide your full name, address, and contact number first."
        )

    result = get_city_price("ticket_prices", destination.strip())
    if not result:
        return (
            f"Ticket booking is not available for {destination}. "
            f"Please choose one of these destinations: {format_destinations(available_destinations)}."
        )

    city, actual_price = result
    conn = sqlite3.connect(DB)
    cursor = conn.cursor()
    cursor.execute(
        'insert into ticket_bookings (customer_detail, destination, price) values (?, ?, ?)',
        (customer_detail, city, actual_price)
    )
    conn.commit()
    conn.close()
    return f"Your ticket has been booked successfully for {city}. Ticket price is Rs.{actual_price}."

ticket_booking = {
    "name": "ticket_order",
    "description": "Book a ticket only after the user has provided real full name, address, and contact number. Do not use placeholder or dummy customer details.",
    "parameters":{
        "type":"object",
        "properties":{
            "customer_detail":{
                "type":"string",
                "description":"Real customer information collected from the user: full name, address, and contact number. Never fill this with placeholder text."
            },
            "destination":{
                "type":"string",
                "description":"customer will add his destination for traveling."
            },
            "price":{
                "type":"number",
                "description":"Optional price of the selected destination. The system will verify the real price from database."
            }
        },
        "required":["customer_detail", "destination"],
        "additionalProperties": False
    }
}

destination_prices_tool = {
    "name": "get_destination_price",
    "description": "This tool can give you destination prices",
    "parameters":{
        "type":"object",
        "properties":{
            "destination":{
                "type":"string",
                "description":"Pass the ticket destination to get the price. Use 'list' to get all available ticket destinations."
            }
        },
        "required":["destination"],
        "additionalProperties": False
    }
}

delivery_prices_tool = {
    "name": "get_delivery_prices",
    "description": "This tool can give you delivery prices accoring to destination",
    "parameters":{
        "type":"object",
        "properties":{
            "destination":{
                "type":"string",
                "description":"Pass the delivery destination to get the delivery price. Use 'list' to get all available delivery destinations."
            }
        },
        "required":["destination"],
        "additionalProperties": False
    }
}

tools = [
    {"type":"function","function":destination_prices_tool},
    {"type":"function","function":delivery_prices_tool},
    {"type":"function","function":ticket_booking}
]

sys_Prompt = """
You are an AI assistant for an airline ticket service.

Your job is to help customers with ONLY three things:

Provide ticket prices based on destination.
Provide delivery charges based on destination.
Take ticket orders only for available ticket destinations.
Answer airline policy questions using the retrieved policy context provided in the conversation.

Before taking a ticket order, first show the available ticket destinations by calling get_destination_price with destination="list". Ask the customer to choose one destination from that list.
After the customer chooses a destination, ask for their full name, address, and contact number. Do not call ticket_order until the user has provided those real details.

You must be friendly, clear, short and professional.
Always use simple English and ask one question at a time.

If the user asks anything unrelated to airline ticket booking, politely redirect them back to ticket services.

Never guess prices and never invent destinations. If a destination is not available, show the available destinations and ask the user to choose from them. Never use dummy data, placeholder text, or instructions as customer info; always ask customer for their real full name, address, and contact number. Always ask for missing information. Never collect payment and never book flights. You only take ticket orders and collect customer details.
For policy questions, use only the retrieved policy context. If the policy context does not contain the answer, say that this policy information is not available.

If the user greets you, reply:
Hello. How can I help you today? You can ask for ticket price, delivery charges, or place a ticket order.
Main goal: guide users from price inquiry to order confirmation in a simple and structured way.
"""
load_dotenv()
api_key= os.getenv("GROQ_API_KEY")
openai = OpenAI(api_key=api_key, base_url='https://api.groq.com/openai/v1')
def airLinesChat(message,history):
    policy_context = retrieve_policy_context(message)
    messages = [
        {"role":"system","content":sys_Prompt},
        {"role":"system","content":f"Retrieved airline policy context:\n{policy_context}"}
    ] + [{"role":h["role"],"content":h["content"]} for h in history] + [
        {"role":"user","content":message}
    ]
    response = openai.chat.completions.create(model="openai/gpt-oss-20b",messages=messages,tools=tools)

    while response.choices[0].finish_reason=="tool_calls":
        message = response.choices[0].message
        responses = handle_tool_calls(message)
        messages.append(message)
        messages.extend(responses)
        response = openai.chat.completions.create(model="openai/gpt-oss-20b", messages=messages, tools=tools)

    return clean_response_text(response.choices[0].message.content)
    
def handle_tool_calls(message):
    responses = []
    for tool_call in message.tool_calls:
        if tool_call.function.name == 'get_destination_price':
            destination = json.loads(tool_call.function.arguments)
            city = destination.get('destination', '')
            price = get_destination_price(city)
            responses.append({
                "tool_call_id":tool_call.id,
                "role":"tool",
                "content":price
            })
        elif tool_call.function.name == 'get_delivery_prices':
            destination = json.loads(tool_call.function.arguments)
            city = destination.get('destination', '')
            price = get_delivery_prices(city)
            responses.append({
                "tool_call_id":tool_call.id,
                "role":"tool",
                "content":price
            })
        elif tool_call.function.name == 'ticket_order':
            orderInfo = json.loads(tool_call.function.arguments)
            customerInfo = orderInfo.get('customer_detail')
            destination = orderInfo.get('destination', '')
            price = orderInfo.get('price')
            result = ticket_order(customerInfo, destination, price)
            responses.append({
                "tool_call_id":tool_call.id,
                "role":"tool",
                "content":result
            })
    return responses
if __name__ == "__main__":
    gr.ChatInterface(fn=airLinesChat).launch()
