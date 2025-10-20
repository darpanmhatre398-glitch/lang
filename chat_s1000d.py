import json
import os
from lxml import etree
from pydantic import BaseModel, Field
from typing import List

# RAG Libraries
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.text_splitter import RecursiveCharacterTextSplitter

# --- Configuration ---
SNS_FILE = 'gsv.json'
DM_DIR = 'data_modules'
VECTOR_DB_DIR = 's1000d_chroma_db'
LLM_MODEL = "llama3.2:latest" # Ensure this model is pulled in Ollama
EMBEDDING_MODEL = "all-MiniLM-L6-v2" 
PROJECT_MODEL_IC = "MYSPECSHIP"
PROJECT_SDC = "AA"

# --- Mock Data Module XML (Replace with your actual XML files) ---
MOCK_DM_CONTENT = {
    "A1300_01": """
    <dmodule>
        <identAndStatusSection>
            <dmAddress><dmc modelIdentCode="MYSPECSHIP" systemCode="A1" subSystemCode="30" subSubSystemCode="0" unitAssemblyCode="01" ... /></dmAddress>
        </identAndStatusSection>
        <content>
            <proced>
                <procedStep><title>Removal Procedure for Steam Generator.</title>
                <step><para>1. Ensure all pressure is vented from the system.</para></step>
                <step><para>2. Disconnect the main steam line (A1-30-01-01).</para></step>
                <step><para>3. Unbolt the base mounting plate and lift unit with crane.</para></step>
                </procedStep>
            </content>
    </dmodule>
    """,
    "B6100_02": """
    <dmodule>
        <identAndStatusSection>
            <dmAddress><dmc modelIdentCode="MYSPECSHIP" systemCode="B6" subSystemCode="10" subSubSystemCode="0" unitAssemblyCode="02" ... /></dmAddress>
        </identAndStatusSection>
        <content>
            <descript>
                <para>The watertight door system provides access and maintains hull integrity.</para>
                <para>Maintenance of the door hinges (P/N 12345) must occur every 100 operating hours.</para>
            </descript>
        </content>
    </dmodule>
    """
}

# --- Pydantic Data Model for SNS and Chunks ---
class SNSNode(BaseModel):
    """Represents a node in the S1000D SNS hierarchy."""
    system_code: str
    subsystem_code: str
    title: str
    definition: str

class DataChunk(BaseModel):
    """Represents a chunk of text stored in the Vector DB."""
    text: str
    dmc: str = Field(description="Full S1000D Data Module Code.")
    sns_system: str = Field(description="A1, B6, etc.")
    sns_subsystem: str = Field(description="30, 10, etc.")

# --- 1. INDEXING PHASE ---

def load_sns_master_index(file_path=SNS_FILE) -> List[SNSNode]:
    """Loads the SNS data from gsv.json and flattens it into Pydantic models."""
    if not os.path.exists(file_path):
        print(f"Error: SNS file not found at {file_path}")
        return []

    with open(file_path, 'r') as f:
        data = json.load(f)
        sns_list = data.get('fullContent', data)

    # Flatten the hierarchical structure into a list of SNSNode objects
    nodes = []
    for system_group in sns_list:
        for subsystem in system_group['subsystems']:
            sys_code = subsystem['system_code']
            for sub_subsystem in subsystem['sub_subsystems']:
                # Simple extraction, ignoring the full -XX-X structure for simplicity here
                sns_node = SNSNode(
                    system_code=sys_code,
                    subsystem_code=sub_subsystem['subsystem_code'].strip('-'),
                    title=subsystem['title'] + " / " + sub_subsystem['title'],
                    definition=sub_subsystem.get('definition', 'N/A')
                )
                nodes.append(sns_node)
    return nodes

def parse_and_chunk_dms(dm_contents: dict) -> List[DataChunk]:
    """
    Parses S1000D XML content, extracts text, and creates DataChunk objects.
    This simulates reading multiple XML files.
    """
    chunks = []
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        length_function=len
    )

    for dmc_id, xml_content in dm_contents.items():
        try:
            root = etree.fromstring(xml_content.encode('utf-8'))
            
            # --- Extract DMC Metadata ---
            dm_address = root.find('.//dmAddress/dmc')
            if dm_address is None:
                raise ValueError("dmc tag not found in XML.")
                
            model_ic = dm_address.attrib.get('modelIdentCode', PROJECT_MODEL_IC)
            sys_code = dm_address.attrib.get('systemCode')
            subsys_code = dm_address.attrib.get('subSystemCode')
            sub_subsys_code = dm_address.attrib.get('subSubSystemCode')
            
            # Create a simplified metadata string (full DMC generation is complex, this is RAG-focused)
            dmc_base = f"DMC-{model_ic}-{PROJECT_SDC}-{sys_code}{subsys_code}{sub_subsys_code}-{dmc_id}_EN-US"
            
            # --- Extract Text Content ---
            content_element = root.find('.//content')
            if content_element is not None:
                raw_text = etree.tostring(content_element, encoding='utf-8', method='text').decode('utf-8')
                
                # Split the text into smaller, RAG-friendly chunks
                texts = text_splitter.split_text(raw_text)
                
                for i, text in enumerate(texts):
                    chunks.append(DataChunk(
                        text=text.strip(),
                        dmc=dmc_base,
                        sns_system=sys_code,
                        sns_subsystem=subsys_code
                    ))

        except Exception as e:
            print(f"Error processing {dmc_id}: {e}")
            
    return chunks

def index_data(chunks: List[DataChunk]):
    """Creates embeddings and stores them in ChromaDB."""
    print("Starting indexing process...")

    # Initialize Embedding Model
    embeddings = SentenceTransformerEmbeddings(model_name=EMBEDDING_MODEL)

    # Prepare data for ChromaDB
    texts = [chunk.text for chunk in chunks]