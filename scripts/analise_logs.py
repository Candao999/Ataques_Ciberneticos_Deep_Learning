import re
import pandas as pd
import numpy as np
import os
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from scripts.feature_extractor import extract_features 

# --- CONFIGURAÇÕES ---
MODEL_PATH = 'models/xss_model_nn.keras'
LOG_INPUT = 'data/app_logs.log.txt'
REPORT_OUTPUT = 'reports/analise_nn_xss.csv'
TOTAL_FEATURES_MODELO = 67

def mapear_para_nn(dados_extraidos, total_features=TOTAL_FEATURES_MODELO):
    """
    Converte os dados do extrator em um array NumPy plano.
    Ajustado para preencher 67 colunas conforme exigido pelo modelo.
    """
    # Cria o vetor com o tamanho exato que o seu modelo espera 
    vetor_input = np.zeros(total_features)
    
    if isinstance(dados_extraidos, dict):
        valores = list(dados_extraidos.values())
    else:
        valores = dados_extraidos
    
    # Preenche o vetor com o que tem (que são 66)
    # A 67ª coluna ficará como 0 (neutra) para não quebrar a execução
    for i in range(min(len(valores), total_features)):
        vetor_input[i] = valores[i]
        
    return vetor_input

def analisar_logs_neural_network():
    # 1. Carrega o modelo de Rede Neural
    if not os.path.exists(MODEL_PATH):
        print(f"Erro: Modelo NN não encontrado em {MODEL_PATH}")
        return
    
    # Tenta carregar o modelo tratando possíveis avisos de ambiente
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print(f"--- Modelo de Rede Neural carregado com sucesso ---")
    except Exception as e:
        print(f"Erro ao carregar o modelo: {e}")
        return

    # 2. Regex para extração
    regex_log = r"(?P<data>\d{4}-\d{2}-\d{2}T[\d:.-]+).*?IP:\s*(?P<ip>[\w\.:]+).*?BODY:\s*(?P<body>\{.*\})"
    
    dados_para_relatorio = []
    lista_vetores_features = []

    if not os.path.exists(LOG_INPUT):
        print(f"Erro: Arquivo {LOG_INPUT} não encontrado.")
        return

    # 3. Processamento e Extração
    print(f"Iniciando leitura de: {LOG_INPUT}")
    with open(LOG_INPUT, 'r', encoding='utf-8') as f:
        for linha in f:
            match = re.search(regex_log, linha)
            if match:
                body = match.group('body')
                
                # Extração das características
                dict_feats = extract_features(body)
                
                # Mapeamento seguro
                vetor = mapear_para_nn(dict_feats, total_features=TOTAL_FEATURES_MODELO)
                
                lista_vetores_features.append(vetor)
                dados_para_relatorio.append({
                    'Data/Hora': match.group('data'),
                    'IP': match.group('ip'),
                    'Payload': body
                })

    if not lista_vetores_features:
        print("Aviso: Nenhum log válido foi encontrado pelo Regex.")
        return

    # 4. Normalização
    X_input = np.array(lista_vetores_features)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_input)

    # 5. Predição em Lote
    print(f"Analisando {len(X_scaled)} payloads com a Rede Neural...")
    predicoes_prob = model.predict(X_scaled, verbose=0)

    # 6. Lógica do Guardião e Classificação Final
    for i, prob in enumerate(predicoes_prob):
        # A probabilidade geralmente vem em formato de lista/array [[valor]]
        confianca = prob[0] if isinstance(prob, (np.ndarray, list)) else prob
        
        # Heurística manual (Guardião) para reforçar ataques claros
        payload_texto = dados_para_relatorio[i]['Payload'].lower()
        evidencia_clara = any(tag in payload_texto for tag in ['<script', 'onerror', 'document.cookie', 'eval(', 'alert('])

        if evidencia_clara:
            classificacao = 'ATAQUE'
            confianca_final = max(float(confianca), 0.95)
        else:
            # Threshold de 0.4 para capturar ataques que o modelo tem dúvida
            classificacao = 'ATAQUE' if confianca > 0.4 else 'NORMAL'
            confianca_final = float(confianca)

        dados_para_relatorio[i]['Classificacao'] = classificacao
        dados_para_relatorio[i]['Confianca'] = f"{confianca_final * 100:.1f}%"

    # 7. Salvar Relatório em CSV
    df_final = pd.DataFrame(dados_para_relatorio)
    
    # Garante que a pasta de relatórios existe
    pasta_reports = os.path.dirname(REPORT_OUTPUT)
    if pasta_reports and not os.path.exists(pasta_reports):
        os.makedirs(pasta_reports)
        
    df_final.to_csv(REPORT_OUTPUT, index=False, encoding='utf-8-sig')

    print(f"\n--- ANÁLISE NN CONCLUÍDA ---")
    print(f"Total Processado: {len(df_final)}")
    print(f"Ataques Detectados: {len(df_final[df_final['Classificacao'] == 'ATAQUE'])}")
    print(f"Relatório salvo em: {REPORT_OUTPUT}")

if __name__ == "__main__":
    analisar_logs_neural_network()