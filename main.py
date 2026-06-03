import os
import sys
import subprocess
import json
import re
import logging
import datetime
import hashlib
import threading
import concurrent.futures
import time
import warnings
from typing import Annotated, Dict, Any, Optional, List

# Silencia os avisos do PyAutogen (override/deprecation) e do DuckDuckGo (rename)
warnings.filterwarnings("ignore", message=".*is being overridden.*")
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message=".*datetime.datetime.utcnow.*")

# ==========================================
# 0. CONFIGURAÇÃO DE LOGS E DIRETÓRIOS E ESTADO
# ==========================================
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    filename=os.path.join("logs", "orchestrator.log"),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

AGENTS_FILE = "agentes_salvos.json"
BASE_WORKSPACE_DIR = "workspaces"
VECTOR_DB_DIR = "memoria_vetorial"

SESSION_CONTEXT = {
    "workspace_dir": "",
    "buscas_recentes": []
}

# ==========================================
# 1. SETUP DE AMBIENTE E DEPENDÊNCIAS (COMPATÍVEL COM MAC)
# ==========================================
def check_and_install_dependencies():
    print(">>> Verificando dependências do ambiente...")
    required_packages = {
        "pyautogen": "autogen",
        "scikit-learn": "sklearn",
        "skl2onnx": "skl2onnx",
        "onnx": "onnx",
        "xgboost": "xgboost",
        "chromadb": "chromadb",
        "sentence-transformers": "sentence_transformers",
        "requests": "requests"
    }
    missing_pip = []
    
    for pip_name, import_name in required_packages.items():
        try:
            __import__(import_name)
        except ImportError:
            missing_pip.append(pip_name)
            
    if missing_pip:
        print(f"\n[AVISO] Faltam as seguintes dependências: {', '.join(missing_pip)}")
        resp = input("Deseja instalar todas as bibliotecas necessárias automaticamente agora? (S/N): ").strip().upper()
        if resp == 'S':
            print(">>> Instalando dependências...")
            try:
                # Usa sys.executable para garantir a instalação no ambiente Python atual (ideal para Mac/venv)
                subprocess.check_call([sys.executable, "-m", "pip", "install", *missing_pip])
                print(">>> Dependências instaladas com sucesso!")
            except subprocess.CalledProcessError as e:
                print(f"\n[ERRO] Falha ao instalar dependências: {e}")
                sys.exit(1)
        else:
            print(f"\n[ERRO] Instale manualmente com: pip install {' '.join(missing_pip)}")
            sys.exit(1)

    try:
        subprocess.run(["ollama", "list"], capture_output=True, text=True, check=True, timeout=10)
        print(">>> Serviço Ollama está ativo.")
    except subprocess.TimeoutExpired:
        print("\n[ERRO] Timeout ao contatar Ollama. Verifique se o serviço está ativo.")
        sys.exit(1)
    except FileNotFoundError:
        print("\n[ERRO] Ollama não encontrado. No macOS, certifique-se de que o instalou (https://ollama.com) e que a aplicação está aberta.")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERRO] Falha ao conectar ao Ollama: {e}")
        sys.exit(1)

# Executa verificação via argumento ou na inicialização padrão
if len(sys.argv) > 1 and sys.argv[1].lower() == "setup":
    check_and_install_dependencies()
    print(">>> Setup concluído com sucesso!")
    sys.exit(0)
else:
    check_and_install_dependencies()

# Importações seguras após garantia de dependências
import autogen
import chromadb

# ==========================================
# 2. INICIALIZAÇÃO DA MEMÓRIA VETORIAL E EPISÓDICA
# ==========================================
CHROMA_CLIENT = chromadb.PersistentClient(path=VECTOR_DB_DIR)
MEMORY_COLLECTION = CHROMA_CLIENT.get_or_create_collection(name="base_conhecimento")
EXECUTION_COLLECTION = CHROMA_CLIENT.get_or_create_collection(name="memoria_execucao")

# ==========================================
# 3. CONFIGURAÇÕES DOS MODELOS (MULTI-MODELO)
# ==========================================
BASE_OLLAMA_URL = "http://localhost:11434/v1"

MODELOS_DISPONIVEIS = {
    "1": {
        "nome": "llama3.1:8b",
        "descricao": "generalista, bom para tarefas diversas e código"
    },
    "2": {
        "nome": "qwen2.5-coder:7b",
        "descricao": "especialista em programação e lógica"
    },
    "3": {
        "nome": "mistral:7b",
        "descricao": "bom equilíbrio entre desempenho e qualidade"
    }
}

def get_llm_config(model_name: str) -> Dict[str, Any]:
    return {
        "config_list": [{
            "model": model_name,
            "api_key": "Ollama",
            "base_url": BASE_OLLAMA_URL,
            "price": [0, 0]
        }],
        "temperature": 0.1,
        "timeout": 600,
        "max_tokens": 4096
    }

DEFAULT_MODEL = "qwen3:8b"

# ==========================================
# 4. INTERFACES E WORKSPACE
# ==========================================
def setup_env_config(headless=False):
    if headless:
        return False, False
        
    print("\n--- CONFIGURAÇÃO DE RECURSOS ---")
    usar_internet = input("1) Permitir acesso à Internet para buscas? (S/N): ").strip().upper() == 'S'

    print("\n--- CONFIGURAÇÃO DE SEGURANÇA (SANDBOX) ---")
    usar_docker = input("2) Rodar código em Docker? (S/N): ").strip().upper() == 'S'
    
    docker_img = False
    if usar_docker:
        novo = input("2.1) Usar imagem Python nova? (S/N): ").strip().upper() == 'S'
        if novo:
            img = input("2.2) Nome da imagem (padrão: python:3.11-slim): ").strip()
            docker_img = img if img else "python:3.11-slim"
        else:
            img = input("2.2) Nome da imagem Docker existente: ").strip()
            docker_img = img if img else "python:3.11-slim"
            
    return docker_img, usar_internet

def setup_session_workspace():
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    session_dir = os.path.join(BASE_WORKSPACE_DIR, f"session_{timestamp}")
    os.makedirs(session_dir, exist_ok=True)
    return session_dir

# ==========================================
# 5. FERRAMENTAS GLOBAIS
# ==========================================
def _safe_path(filename: str) -> str:
    workspace_dir = SESSION_CONTEXT.get("workspace_dir")
    if not workspace_dir:
        raise RuntimeError("Workspace não inicializado. Impossível acessar os arquivos.")
        
    base_dir = os.path.realpath(workspace_dir)
    full_path = os.path.realpath(os.path.join(base_dir, filename))

    if os.path.commonpath([base_dir, full_path]) != base_dir:
        raise ValueError("Tentativa de Path Traversal detectada!")
    return full_path

def write_file(filename: Annotated[str, "Nome do arquivo"], content: Annotated[str, "Conteúdo do arquivo"]) -> str:
    """Salva conteúdo em um arquivo no workspace."""
    try:
        path = _safe_path(filename)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        logging.info(f"Arquivo escrito: {path}")
        return f"[SISTEMA] Sucesso: Arquivo salvo em {path}"
    except Exception as e:
        return f"[SISTEMA] Erro ao escrever arquivo: {e}"

def read_file(filename: Annotated[str, "Nome do arquivo para ler"]) -> str:
    """Lê o conteúdo de um arquivo no workspace."""
    try:
        path = _safe_path(filename)
        if not os.path.exists(path):
            return f"[SISTEMA] Erro: Arquivo '{filename}' não encontrado."
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return f"[SISTEMA] Erro ao ler arquivo: {e}"

def list_files() -> str:
    """Lista todos os arquivos no diretório."""
    workspace_dir = SESSION_CONTEXT["workspace_dir"]
    files = []
    for root, _, filenames in os.walk(workspace_dir):
        for file in filenames:
            files.append(os.path.relpath(os.path.join(root, file), workspace_dir))
    return "[SISTEMA] Arquivos no projeto:\n" + "\n".join(files) if files else "[SISTEMA] Diretório vazio."

def memorizar(tema: Annotated[str, "O tema da informação"], conteudo: Annotated[str, "O conteúdo a memorizar"]) -> str:
    """Guarda uma informação na memória vetorial."""
    if not conteudo.strip():
        return "[MEMÓRIA] Conteúdo vazio, nada foi guardado."
    try:
        doc_id = hashlib.md5(conteudo.encode('utf-8')).hexdigest()
        MEMORY_COLLECTION.upsert(documents=[conteudo], metadatas=[{"tema": tema}], ids=[doc_id])
        logging.info(f"Nova memória adicionada: {tema}")
        return f"[MEMÓRIA] Informação sobre '{tema}' salva com sucesso."
    except Exception as e:
        logging.error(f"Erro ao memorizar: {e}")
        return f"[MEMÓRIA] Erro ao salvar: {e}"

def lembrar(pergunta: Annotated[str, "O que deseja procurar na memória?"]) -> str:
    """Procura e recupera informações da base de conhecimentos."""
    pergunta_limpa = pergunta.lower().strip()
    
    if pergunta_limpa in SESSION_CONTEXT["buscas_recentes"]:
        return "[AVISO DO SISTEMA] Pesquisa repetida bloqueada. Prossiga com as informações que já possui ou mude a estratégia."
    
    SESSION_CONTEXT["buscas_recentes"].append(pergunta_limpa)
    if len(SESSION_CONTEXT["buscas_recentes"]) > 5:
        SESSION_CONTEXT["buscas_recentes"].pop(0)

    try:
        results = MEMORY_COLLECTION.query(query_texts=[pergunta], n_results=2)
        if not results['documents'] or not results['documents'][0]:
            return "[MEMÓRIA] Não encontrei informações na base."
        
        documentos = results['documents'][0]
        distancias = results.get('distances', [[0] * len(documentos)])[0]
        
        memorias_validas = []
        for doc, dist in zip(documentos, distancias):
            if dist < 1.5: 
                memorias_validas.append(doc)
        
        if not memorias_validas:
            return "[MEMÓRIA] Nenhuma informação estritamente relacionada a este tema foi encontrada."

        respostas = "\n\n---\n\n".join(memorias_validas)
        return f"[MEMÓRIA] Resultados encontrados:\n{respostas}"
    except Exception as e:
        return f"[MEMÓRIA] Erro na consulta: {e}"

def pesquisar_web(query: Annotated[str, "O termo a pesquisar na internet"]) -> str:
    """Pesquisa informações na internet. Ferramenta essencial para dados reais ou desconhecidos."""
    import requests
    url = "https://lite.duckduckgo.com/lite/"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    try:
        # Usando duckduckgo lite via POST para evitar bloqueios no bot
        r = requests.post(url, headers=headers, data={"q": query}, timeout=10)
        clean_text = re.sub(r'<[^>]+>', ' ', r.text) # Remove tags HTML básicas
        clean_text = re.sub(r'\s+', ' ', clean_text).strip()
        return clean_text[:3000] # Limita o tamanho para o LLM
    except Exception as e:
        return f"[ERRO] Falha ao pesquisar na internet: {e}"

# ==========================================
# 6. NOVAS FUNÇÕES PARA AS MELHORIAS
# ==========================================

# 6.1 Planejamento Hierárquico Real
def criar_plano_hierarquico(tarefa: str, especialistas: List[Dict]) -> Dict:
    pass

# 6.2 Execução Paralela de Agentes
def executar_subtarefas_paralelo(subtasks: List[Dict], agents_data: List[Dict], docker_config, usar_internet, workspace_dir):
    resultados = {}
    
    def executar_subtarefa(subtask):
        nome_resp = subtask["responsavel"]
        descricao = subtask["descricao"]
        agente_data = next((a for a in agents_data if a["name"] == nome_resp), None)
        if not agente_data:
            return nome_resp, f"Erro: Agente {nome_resp} não encontrado."
        
        sub_workspace = os.path.join(workspace_dir, f"subtask_{nome_resp}_{int(time.time())}")
        os.makedirs(sub_workspace, exist_ok=True)
        SESSION_CONTEXT["workspace_dir"] = sub_workspace
        
        user_proxy_sub = autogen.UserProxyAgent(
            name=f"Admin_{nome_resp}",
            system_message="Administrador humano para subtarefa.",
            code_execution_config={"work_dir": sub_workspace, "use_docker": docker_config, "timeout": 60},
            human_input_mode="NEVER",
            max_consecutive_auto_reply=5,
        )
        agente_sub = autogen.AssistantAgent(
            name=nome_resp,
            system_message=agente_data["system_message"],
            llm_config=get_llm_config(agente_data["model"])
        )
        
        MODELOS_SEM_TOOLS = ["deepseek-coder-v2"]
        nome_modelo = agente_data["model"]
        if nome_modelo not in MODELOS_SEM_TOOLS:
            autogen.agentchat.register_function(write_file, caller=agente_sub, executor=user_proxy_sub, name="write_file")
            autogen.agentchat.register_function(read_file, caller=agente_sub, executor=user_proxy_sub, name="read_file")
            autogen.agentchat.register_function(list_files, caller=agente_sub, executor=user_proxy_sub, name="list_files")
            autogen.agentchat.register_function(memorizar, caller=agente_sub, executor=user_proxy_sub, name="memorizar")
            autogen.agentchat.register_function(lembrar, caller=agente_sub, executor=user_proxy_sub, name="lembrar")
            if usar_internet:
                autogen.agentchat.register_function(pesquisar_web, caller=agente_sub, executor=user_proxy_sub, name="pesquisar_web")
        
        user_proxy_sub.initiate_chat(agente_sub, message=descricao, clear_history=True)
        ultima = None
        for msg in reversed(user_proxy_sub.chat_messages[agente_sub]):
            if msg.get('content') and msg.get('name') != f"Admin_{nome_resp}":
                ultima = msg['content']
                break
        return nome_resp, ultima or "[Sem resposta]"
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(subtasks)) as executor:
        futures = {executor.submit(executar_subtarefa, st): st for st in subtasks}
        for future in concurrent.futures.as_completed(futures):
            nome, resultado = future.result()
            resultados[nome] = resultado
    
    SESSION_CONTEXT["workspace_dir"] = workspace_dir
    return resultados

# 6.3 Avaliação Automática de Qualidade
def avaliar_qualidade(resposta_final: str, criterios: str = "clareza, correção, completude") -> Dict:
    avaliador_config = get_llm_config(DEFAULT_MODEL)
    avaliador = autogen.AssistantAgent(
        name="QualityEvaluator",
        system_message="Você é um avaliador de qualidade. Dada uma resposta final e critérios, atribua uma pontuação de 1 a 10 e forneça sugestões de melhoria. Responda APENAS em JSON no formato: {\"score\": int, \"sugestoes\": \"...\"}",
        llm_config=avaliador_config
    )
    user_proxy_avaliador = autogen.UserProxyAgent(
        name="AdminAvaliador",
        code_execution_config=False,
        human_input_mode="NEVER",
        max_consecutive_auto_reply=0
    )
    user_proxy_avaliador.initiate_chat(
        avaliador,
        message=f"Avalie a seguinte resposta com base nos critérios: {criterios}\n\nResposta:\n{resposta_final}",
        clear_history=True
    )
    for msg in reversed(user_proxy_avaliador.chat_messages[avaliador]):
        if msg.get('content') and msg.get('name') != 'AdminAvaliador':
            conteudo = msg['content']
            try:
                texto_limpo = conteudo.strip()
                # Remove marcações de bloco de código markdown caso o LLM as adicione
                if "```json" in texto_limpo:
                    texto_limpo = texto_limpo.split("```json")[1].split("```")[0].strip()
                elif "```" in texto_limpo:
                    texto_limpo = texto_limpo.split("```")[1].split("```")[0].strip()

                match = re.search(r'\{.*\}', texto_limpo, re.DOTALL)
                if match:
                    return json.loads(match.group())
                else:
                    return {"score": 5, "sugestoes": "Não foi possível avaliar automaticamente. Padrão JSON não encontrado."}
            except Exception as e:
                return {"score": 5, "sugestoes": f"Erro ao interpretar avaliação: {e}"}
    return {"score": 5, "sugestoes": "Sem resposta do avaliador."}

# 6.4 Aprendizado Real (apenas memória vetorial)
def aprender_com_execucao(tarefa: str, resposta: str, sucesso: bool = True):
    if sucesso and resposta:
        resumo = resposta[:500] + ("..." if len(resposta) > 500 else "")
        tema = f"aprendizado: {tarefa[:50]}"
        memorizar(tema, f"Solução bem-sucedida para: {tarefa}\n\n{resumo}")
        logging.info(f"Aprendizado armazenado para: {tarefa[:50]}")

# ==========================================
# 7. GERENCIAMENTO E CONSTRUÇÃO DE AGENTES
# ==========================================
def escolher_modelo_interativo(padrao="llama3.1:8b"):
    print("\nModelos disponíveis (com suporte a tools):")
    for key, info in MODELOS_DISPONIVEIS.items():
        print(f"  {key}) {info['nome']} - {info['descricao']}")
    while True:
        escolha = input(f"Modelo (deixe em branco para {padrao}): ").strip()
        if escolha == "":
            return padrao
        if escolha in MODELOS_DISPONIVEIS:
            return MODELOS_DISPONIVEIS[escolha]["nome"]
        print("Número inválido. Por favor, escolha um número da lista.")

def create_agents_interactive():
    agents_data = []
    print("\n--- CRIANDO NOVA EQUIPE (MULTI-MODELO) ---")
    try:
        num_agents = max(1, min(int(input("Quantos agentes especialistas (1-10)? ")), 10))
    except ValueError:
        num_agents = 2

    for i in range(num_agents):
        print(f"\n--- Agente {i+1} ---")
        raw_name = input("Nome: ").strip()
        name = re.sub(r'[^a-zA-Z0-9_]', '', raw_name)
        if not name or name.isdigit():
            name = f"Agente_{name if name else i+1}"
        
        role = input(f"Função (ex: 'Especialista em Python'): ").strip()
        if not role:
            role = "Assistente especialista em programação e análise lógica."
        
        model = escolher_modelo_interativo()
        
        agents_data.append({
            "name": name,
            "system_message": role,
            "model": model
        })
    return agents_data

def build_autogen_team(agents_data, docker_config, usar_internet, workspace_dir):
    SESSION_CONTEXT["workspace_dir"] = workspace_dir
    
    def is_termination(msg):
        content = msg.get("content", "")
        if content is None:
            return False
        # Termina apenas se a palavra TERMINATE estiver EXATAMENTE isolada na última linha do texto
        linhas = [linha.strip().upper() for linha in content.split('\n') if linha.strip()]
        if linhas:
            return linhas[-1] == "TERMINATE"
        return False

    user_proxy = autogen.UserProxyAgent(
        name="Admin",
        system_message="Administrador humano. Executa o código quando necessário.",
        code_execution_config={"work_dir": workspace_dir, "use_docker": docker_config, "timeout": 60},
        human_input_mode="NEVER",
        max_consecutive_auto_reply=5,
        is_termination_msg=is_termination,
        default_auto_reply="" # Evita que responda "TERMINATE" imediatamente caso não tenha input
    )
    
    assistant_agents = []
    usar_equipe_completa = True
    
    if len(agents_data) == 1 and agents_data[0]["model"] == "llama3.1:8b":
        usar_equipe_completa = False
        print("[INFO] Modo otimizado: apenas o agente especialista será utilizado (resposta mais rápida).")

    if usar_equipe_completa:
        nomes_agentes = [a["name"] for a in agents_data]
        nomes_str = ", ".join(nomes_agentes)
        
        planner_msg = (
            "Você é o Agente Planejador. Sua função é criar um plano hierárquico e coordenar a equipe. "
            f"A SUA EQUIPE TEM OS SEGUINTES AGENTES DISPONÍVEIS: {nomes_str}. "
            "MUITO IMPORTANTE: Você NÃO deve escrever código. O seu papel é apenas organizar. "
            "Para cada tarefa principal, você deve dividi-la em subtarefas independentes sempre que possível. "
            "Para delegar, você deve mencionar EXPLICITAMENTE o nome do agente especializado a quem se dirige no meio da sua mensagem "
            "(Exemplo: '@NomeDoAgente, por favor crie o código Python baseado nesta estrutura'). "
            "NÃO invente nomes de agentes. Use APENAS os nomes listados acima. "
            "Se as subtarefas forem independentes, indique isso claramente para que possam ser executadas em paralelo. "
            "Você pode usar 'lembrar' para procurar informações antigas. "
            "MUITO IMPORTANTE: NUNCA escreva a palavra 'TERMINATE' enquanto estiver delegando tarefas ou se a tarefa global ainda estiver em andamento. "
            "Você só deve enviar a palavra 'TERMINATE' isolada na sua última linha quando TODOS os agentes tiverem entregue a versão final e completa do que foi pedido (ex: código validado e funcional)."
        )
        planner = autogen.AssistantAgent(
            name="Planner_Geral",
            system_message=planner_msg,
            llm_config=get_llm_config(DEFAULT_MODEL),
            is_termination_msg=is_termination
        )
        assistant_agents.append(planner)

        debugger_msg = (
            "Você é o Agente Debugger Sênior. Sua função é agir APENAS em caso de erro na execução de código. "
            "Se o código rodou bem, não fale. Se houver erro, use 'read_file' para ler o código, "
            "descubra o bug, e use 'write_file' para gravar a correção. "
            "Após resolver, avise a equipe e termine a sua participação."
        )
        debugger = autogen.AssistantAgent(
            name="Debugger_Senior",
            system_message=debugger_msg,
            llm_config=get_llm_config(DEFAULT_MODEL),
            is_termination_msg=is_termination
        )
        assistant_agents.append(debugger)

    for data in agents_data:
        system_msg = data["system_message"]
        
        if usar_internet:
            system_msg += (
                " Se não souber a resposta ou a ferramenta 'lembrar' não encontrar a informação, você deve OBRIGATORIAMENTE usar a ferramenta 'pesquisar_web'. "
                "MUITO IMPORTANTE: Ao pesquisar sobre programação (ex: Python, C++), formule a sua query SEMPRE em INGLÊS para obter melhores resultados. "
            )
            
        system_msg += "\n\nREGRA VITAL: Quando concluir a sua parte, ou se não houver mais nada a fazer, avise a equipe sobre os resultados. NUNCA escreva a palavra 'TERMINATE'. O encerramento será responsabilidade do Planner_Geral após tudo estar concluído. IMPORTANTE: Não fique preso em loops. Se chamar uma ferramenta e ela não retornar informação útil, tente outra ferramenta antes de desistir. Use o seu próprio conhecimento e siga em frente apenas se todas as opções falharem."
        
        agent = autogen.AssistantAgent(
            name=data["name"],
            system_message=system_msg,
            llm_config=get_llm_config(data["model"]),
            is_termination_msg=is_termination
        )
        assistant_agents.append(agent)

    def safe_register(tool_func, agent_instance):
        autogen.agentchat.register_function(
            tool_func,
            caller=agent_instance,
            executor=user_proxy,
            name=tool_func.__name__,
            description=(tool_func.__doc__ or "").strip() or f"Tool {tool_func.__name__}"
        )

    MODELOS_SEM_TOOLS = ["deepseek-coder-v2"]

    for agent in assistant_agents:
        nome_modelo = ""
        if agent.llm_config and "config_list" in agent.llm_config:
            nome_modelo = agent.llm_config["config_list"][0].get("model", "")
            
        if nome_modelo in MODELOS_SEM_TOOLS:
            logging.info(f"[AVISO] O modelo {nome_modelo} não suporta tools. Ferramentas desativadas para o agente {agent.name}.")
            continue 

        safe_register(write_file, agent)
        safe_register(read_file, agent)
        safe_register(list_files, agent)
        safe_register(memorizar, agent)
        safe_register(lembrar, agent)
        if usar_internet:
            safe_register(pesquisar_web, agent)
    
    agents_list = [user_proxy] + assistant_agents
    
    groupchat = autogen.GroupChat(
        agents=agents_list,
        messages=[],
        max_round=30,
        speaker_selection_method="auto",
        allow_repeat_speaker=False
    )
    
    manager = autogen.GroupChatManager(
        groupchat=groupchat,
        llm_config=get_llm_config(DEFAULT_MODEL)
    )
    
    try:
        from autogen.agentchat.contrib.capabilities.transform_messages import TransformMessages
        from autogen.agentchat.contrib.capabilities.transforms import MessageHistoryLimiter
        
        context_handling = TransformMessages(
            transforms=[
                MessageHistoryLimiter(max_messages=30)
            ]
        )
        context_handling.add_to_agent(manager)
        logging.info("TransformMessages ativado com sucesso para gestão de histórico.")
    except ImportError:
        logging.warning("Módulo de TransformMessages não encontrado. Atualize o pyautogen se necessário.")
        pass 
    
    return user_proxy, manager

def salvar_resposta(workspace_dir, resposta):
    respostas_dir = os.path.join(workspace_dir, "respostas")
    os.makedirs(respostas_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f"resposta_{timestamp}.txt"
    path = os.path.join(respostas_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(resposta)
    print(f"Resposta guardada em: {path}")

# ==========================================
# 8. LOOP PRINCIPAL (COM MELHORIAS)
# ==========================================
def main():
    headless_prompt = sys.argv[1] if len(sys.argv) > 1 else None
    
    if not headless_prompt:
        os.system('clear' if os.name == 'posix' else 'cls')
        print("=================================================")
        print("    ORQUESTRADOR MULTI-AGENTE COM MEMÓRIA        ")
        print("=================================================")
    
    docker_config, usar_internet = setup_env_config(headless=bool(headless_prompt))
    workspace_dir = setup_session_workspace()
    logging.info(f"Sessão iniciada. Workspace: {workspace_dir}. Docker: {docker_config}. Internet: {usar_internet}")

    agents_data = None
    arquivo_atual = AGENTS_FILE
    
    if not headless_prompt:
        json_files = [f for f in os.listdir() if f.endswith('.json')]
        if json_files:
            print("\n--- EQUIPES SALVAS ENCONTRADAS ---")
            for i, f in enumerate(json_files):
                print(f"  {i+1}) {f}")
            escolha = input("Escolha o número da equipe para carregar (ou deixe em branco para criar nova): ").strip()
            
            if escolha.isdigit() and 1 <= int(escolha) <= len(json_files):
                arquivo_atual = json_files[int(escolha)-1]
                try:
                    with open(arquivo_atual, "r", encoding="utf-8") as f:
                        agents_data = json.load(f)
                        print(f"\n[SISTEMA] Equipe '{arquivo_atual}' carregada com sucesso ({len(agents_data)} especialistas).")
                except json.JSONDecodeError:
                    logging.error(f"Arquivo {arquivo_atual} corrompido.")
                    print(f"\n[ERRO] Falha ao carregar {arquivo_atual}.")
        
        if agents_data:
            while True:
                print("\n--- GERENCIAR EQUIPE ---")
                op = input("Deseja: (1) Editar agente | (2) Adicionar agente | (3) Continuar sem alterações\n> ").strip()
                if op == '3':
                    break
                elif op == '1':
                    print("\nAgentes atuais:")
                    for i, ag in enumerate(agents_data):
                        print(f"  {i+1}) {ag['name']} - {ag['model']}")
                    idx = input("Qual agente deseja editar (número)? ").strip()
                    if idx.isdigit() and 1 <= int(idx) <= len(agents_data):
                        ag = agents_data[int(idx)-1]
                        print(f"\nEditando {ag['name']}...")
                        
                        novo_nome = input(f"Novo nome (atual: {ag['name']}) [Enter para manter]: ").strip()
                        if novo_nome:
                            nome_limpo = re.sub(r'[^a-zA-Z0-9_]', '', novo_nome)
                            ag['name'] = nome_limpo if nome_limpo else ag['name']
                            
                        nova_funcao = input(f"Nova função (atual: {ag['system_message']}) [Enter para manter]: ").strip()
                        if nova_funcao:
                            ag['system_message'] = nova_funcao
                            
                        print(f"Modelo atual: {ag['model']}")
                        novo_modelo = escolher_modelo_interativo(ag['model'])
                        ag['model'] = novo_modelo
                    else:
                        print("Opção inválida.")
                        
                elif op == '2':
                    print("\n--- Adicionando novo agente ---")
                    raw_name = input("Nome: ").strip()
                    name = re.sub(r'[^a-zA-Z0-9_]', '', raw_name)
                    if not name or name.isdigit():
                        name = f"Agente_{len(agents_data)+1}"
                        
                    role = input(f"Função (ex: 'Especialista em Python'): ").strip()
                    if not role:
                        role = "Assistente especialista em programação e análise lógica."
                        
                    model = escolher_modelo_interativo()
                    
                    agents_data.append({
                        "name": name,
                        "system_message": role,
                        "model": model
                    })
                    print(f"[SISTEMA] Agente '{name}' adicionado à equipe.")
                
                if op in ['1', '2']:
                    salvar_op = input("\nSalvar alterações? (1) Sobrescrever atual | (2) Salvar como nova equipe | (3) Não salvar\n> ").strip()
                    if salvar_op == '1':
                        with open(arquivo_atual, "w", encoding="utf-8") as f:
                            json.dump(agents_data, f, ensure_ascii=False, indent=4)
                        print(f"[SISTEMA] Equipe salva em {arquivo_atual}")
                    elif salvar_op == '2':
                        novo_arquivo = input("Nome do novo arquivo (ex: equipe_nova.json): ").strip()
                        if not novo_arquivo.endswith('.json'):
                            novo_arquivo += '.json'
                        with open(novo_arquivo, "w", encoding="utf-8") as f:
                            json.dump(agents_data, f, ensure_ascii=False, indent=4)
                        arquivo_atual = novo_arquivo
                        print(f"[SISTEMA] Equipe salva em {arquivo_atual}")
    else:
        if os.path.exists(AGENTS_FILE):
            try:
                with open(AGENTS_FILE, "r", encoding="utf-8") as f:
                    agents_data = json.load(f)
            except json.JSONDecodeError:
                logging.error("Arquivo de agentes corrompido.")

    if not agents_data:
        if headless_prompt:
            print(f"[ERRO] Modo headless exige o arquivo configurado '{AGENTS_FILE}'.")
            sys.exit(1)
        agents_data = create_agents_interactive()

    user_proxy, manager = build_autogen_team(agents_data, docker_config, usar_internet, workspace_dir)

    while True:
        tarefa = headless_prompt if headless_prompt else input("\nDigite o PROMPT (ou 'sair'): \n> ")
        if tarefa.lower() in ['sair', 'exit', 'quit']:
            break
            
        try:
            # Iniciar chat principal
            user_proxy.initiate_chat(manager, message=tarefa, clear_history=False)
            
            # Obter a resposta final
            ultima_resposta = None
            if manager.groupchat.messages:
                for msg in reversed(manager.groupchat.messages):
                    if msg.get('content') and msg.get('name') != 'Admin':
                        ultima_resposta = msg['content']
                        break
            
            # --- MELHORIA: Avaliação Automática de Qualidade ---
            if ultima_resposta and not headless_prompt:
                print("\n--- Avaliando qualidade da resposta... ---")
                avaliacao = avaliar_qualidade(ultima_resposta)
                print(f"Pontuação: {avaliacao.get('score', 'N/A')}/10")
                if avaliacao.get('sugestoes'):
                    print(f"Sugestões: {avaliacao['sugestoes']}")
                if avaliacao.get('score', 5) < 7:
                    print("Qualidade abaixo do esperado. Deseja solicitar revisão?")
                    revisar = input("Revisar? (S/N): ").strip().upper()
                    if revisar == 'S':
                        user_proxy.send(
                            recipient=manager,
                            message=f"O avaliador deu pontuação {avaliacao['score']} com sugestões: {avaliacao['sugestoes']}. Por favor, revise a resposta."
                        )
                        continue

            # --- MELHORIA: Aprendizado Real (armazenar na memória vetorial) ---
            if ultima_resposta:
                aprender_com_execucao(tarefa, ultima_resposta, sucesso=True)
            
            # Memória episódica
            if ultima_resposta:
                resumo = ultima_resposta[:1000] + ("..." if len(ultima_resposta) > 1000 else "")
                memorizar(f"historico: {tarefa[:50]}", resumo)
                
            if ultima_resposta and not headless_prompt:
                salvar = input("\nDeseja salvar esta resposta final em um arquivo? (S/N): ").strip().upper()
                if salvar == 'S':
                    salvar_resposta(workspace_dir, ultima_resposta)
                    
        except Exception as e:
            print(f"\n[ERRO] A execução falhou. Verifique os logs. Use - cat logs/orchestrator.log")
            logging.error(f"Erro detalhado: {e}", exc_info=True)
        
        if headless_prompt:
            break
            
        print("\n=================================================")
        opcao = input("1) Continuar | 2) Limpar Histórico | 3) Salvar Equipe | 4) Sair\n> ").strip()
        
        if opcao == '2':
            user_proxy.clear_history()
            manager.groupchat.messages.clear()
        elif opcao == '3':
            nome_arquivo = input(f"Nome do arquivo para salvar (padrão: {arquivo_atual}): ").strip()
            if not nome_arquivo:
                nome_arquivo = arquivo_atual
            if not nome_arquivo.endswith('.json'):
                nome_arquivo += '.json'
                
            with open(nome_arquivo, "w", encoding="utf-8") as f:
                json.dump(agents_data, f, ensure_ascii=False, indent=4)
            arquivo_atual = nome_arquivo
            print(f"[SISTEMA] Equipe salva em {arquivo_atual}")
        elif opcao == '4':
            break

if __name__ == "__main__":
    main()
