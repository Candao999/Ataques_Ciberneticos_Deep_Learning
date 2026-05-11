import pandas as pd
import numpy as np
import os

# Configurações de ambiente antes dos imports pesados
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Imports do seu pipeline original
from scripts.train_neural_net import train_model
from scripts.evaluate_model import save_report_as_png

# Import do novo script de análise (Rede Neural)
from scripts.analise_logs import analisar_logs_neural_network

def executar_treinamento():
    print("\n--- [MODO TREINAMENTO] Iniciando Pipeline de Redes Neurais ---")

    path = 'data/dataset_distribuido.csv'
    if not os.path.exists(path):
        print(f"Erro: Arquivo {path} não encontrado na pasta /data!")
        return

    df = pd.read_csv(path).dropna()
    print(f"Total de registros carregados para treino: {len(df)}")

    # Divisão de Features e Label
    X = df.drop(columns=['label']).values
    y = df['label'].values

    print(f"Dimensões do Dataset: {X.shape[1]} características por payload.")

    # Treinamento
    model, history, X_test, y_test, scaler = train_model(X, y)

    # Avaliação e Relatórios
    if not os.path.exists('reports'):
        os.makedirs('reports')
    
    save_report_as_png(model, X_test, y_test)
    
    print("\n--- TREINAMENTO CONCLUÍDO ---")
    print("Modelo salvo em: /models | Gráficos salvos em: /reports")

def executar_analise_de_logs():
    print("\n--- [MODO ANÁLISE] Carregando logs para detecção de XSS ---")
    
    analisar_logs_neural_network()

def menu():
    print("\n" + "="*50)
    print("      IFSP TCC - SISTEMA DE DETECÇÃO XSS")
    print("="*50)
    print("[1] Treinar Novo Modelo (Dataset CSV)")
    print("[2] Analisar Logs Reais (Arquivo TXT)")
    print("[0] Sair")
    return input("\nEscolha uma opção: ")

if __name__ == "__main__":
    while True:
        escolha = menu()
        
        if escolha == '1':
            executar_treinamento()
        elif escolha == '2':
            executar_analise_de_logs()
        elif escolha == '0':
            print("Encerrando sistema...")
            break
        else:
            print("Opção inválida. Tente novamente.")