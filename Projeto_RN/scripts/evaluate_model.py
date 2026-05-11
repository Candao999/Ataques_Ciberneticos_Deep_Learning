import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import numpy as np

def save_report_as_png(model, X_test, y_test):
    # Predição e conversão de probabilidades para classes (0 ou 1)
    y_probs = model.predict(X_test, verbose=0)
    y_pred = (y_probs > 0.5).astype("int32").flatten()
    
    # Geração do Relatório de Texto
    report = classification_report(
        y_test, 
        y_pred, 
        target_names=['Normal', 'Ataque'],
        zero_division=0 
    )
    
    # Criando imagem do relatório de métricas
    plt.figure(figsize=(10, 6))
    plt.text(0.01, 0.5, str(report), {'fontsize': 12}, fontproperties='monospace', va='center')
    plt.axis('off')
    plt.title("Relatório de Qualificação - Redes Neurais (XSS Detection)")
    plt.tight_layout()
    plt.savefig('reports/relatorio_qualificacao_nn.png', dpi=300)
    plt.close()

    # Matriz de Confusão (Visualização de acertos/erros)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal', 'Ataque'], yticklabels=['Normal', 'Ataque'])
    plt.ylabel('Real')
    plt.xlabel('Previsto')
    plt.title('Matriz de Confusão - Modelo Neural')
    plt.savefig('reports/matriz_confusao_nn.png', dpi=300)
    plt.close()
    print("--- Relatórios em PNG gerados na pasta /reports ---")