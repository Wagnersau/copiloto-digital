import streamlit as st
import os
import json # Importamos a biblioteca para lidar com o JSON dos segredos

# Importando as ferramentas da LangChain
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import Tool, AgentExecutor, create_react_agent
from langchain_community.tools import GoogleSearchRun
from langchain_community.utilities import GoogleSearchAPIWrapper
from langchain import hub
from langchain.prompts import PromptTemplate

# --- CONFIGURAÇÃO INTELIGENTE DE SEGREDOS ---

# Verifica se está rodando no Streamlit Cloud
IS_STREAMLIT_CLOUD = os.getenv('STREAMLIT_ENV') == 'sharing'

if IS_STREAMLIT_CLOUD:
    # No Streamlit Cloud, busca os segredos do cofre do Streamlit
    GOOGLE_API_KEY = st.secrets["GOOGLE_API_KEY"]
    SEARCH_API_KEY = st.secrets["SEARCH_API_KEY"]
    SEARCH_ENGINE_ID = st.secrets["SEARCH_ENGINE_ID"]
    # Carrega as credenciais do Google a partir de um segredo de texto
    GOOGLE_CREDENTIALS_DICT = json.loads(st.secrets["GOOGLE_CREDENTIALS_JSON"])
else:
    # Localmente, carrega dos arquivos .env e credentials.json
    from dotenv import load_dotenv
    load_dotenv()
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    SEARCH_API_KEY = os.getenv("SEARCH_API_KEY")
    SEARCH_ENGINE_ID = os.getenv("SEARCH_ENGINE_ID")


# --- Ferramentas do Agente ---
SANDBOX_DIR = os.path.join(os.getcwd(), 'output')
os.makedirs(SANDBOX_DIR, exist_ok=True)

# ... (O resto do código das ferramentas 'safe_join' e 'write_to_file' permanece o mesmo) ...
def safe_join(base, path):
    final_path = os.path.normpath(os.path.join(base, path))
    if not final_path.startswith(os.path.normpath(base)):
        raise ValueError("Acesso a arquivo fora do diretório de trabalho não é permitido.")
    return final_path

def write_to_file(data):
    try:
        filename, content = data.split('|', 1)
        filepath = safe_join(SANDBOX_DIR, filename.strip())
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
        return f"Arquivo '{filename}' salvo com sucesso em '{SANDBOX_DIR}'."
    except Exception as e:
        return f"Erro ao escrever arquivo: {e}"


# --- FUNÇÃO PRINCIPAL DO AGENTE ---
@st.cache_resource
def load_agent():
    print("Carregando o agente com novas instruções...")
    # Usa a chave carregada de forma inteligente
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=GOOGLE_API_KEY, temperature=0)
    
    search_wrapper = GoogleSearchAPIWrapper(google_api_key=SEARCH_API_KEY, google_cse_id=SEARCH_ENGINE_ID)
    search_tool = GoogleSearchRun(api_wrapper=search_wrapper)
    
    tools = [
        Tool(name="Google Search", func=search_tool.run, description="Essencial para responder perguntas sobre eventos atuais, fatos, dados em tempo real, pessoas ou qualquer tópico que você não conheça com 100% de certeza."),
        Tool(name="write_file", func=write_to_file, description="Use para escrever ou criar um arquivo de texto na pasta 'output'. A entrada deve ser o nome do arquivo e o conteúdo separados por '|'.")
    ]
    
    react_prompt = hub.pull("hwchase17/react")
    template = react_prompt.template.replace(
        "Answer the following questions as best you can.",
        """
        Responda às perguntas da melhor forma possível. Você é um Copiloto Digital proativo e eficiente.

        **REGRA DE OURO: Se você não tem 100% de certeza sobre uma informação ou se a pergunta envolve algo recente ou dados em tempo real (clima, posições, notícias, etc.), VOCÊ DEVE usar a ferramenta 'Google Search'. Não hesite em usar suas ferramentas.**
        """
    )
    prompt_template = PromptTemplate.from_template(template)
    
    agent = create_react_agent(llm, tools, prompt_template)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)
    return agent_executor

# --- INTERFACE GRÁFICA DO STREAMLIT ---
st.title("🤖 Copiloto Digital")

if "messages" not in st.session_state:
    st.session_state.messages = []

agent_executor = load_agent()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Como posso te ajudar hoje?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Pensando..."):
            try:
                result = agent_executor.invoke({
                    "input": prompt,
                    "chat_history": st.session_state.messages
                })
                response = result['output']
            except Exception as e:
                response = f"Ocorreu um erro: {e}"
        
        st.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})