import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os

# Silenciar mensagens de sistema do TensorFlow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 

def train_model(X, y):
    # Garantir formato correto para os rótulos
    y = np.array(y).astype('int32').flatten()
    
    # Divisão 70/30 (Treino/Teste)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Normalização (Escalonamento) - Crucial para Redes Neurais
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Arquitetura da Rede Neural Profunda (Deep MLP)
    model = models.Sequential([
        layers.Input(shape=(X_train.shape[1],)),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3), # Camada para evitar overfitting (decorações de padrão)
        layers.Dense(64, activation='relu'),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid') # Saída binária: 0 ou 1
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), 
        loss='binary_crossentropy', 
        metrics=['accuracy']
    )

    # Treinamento com 50 Épocas
    history = model.fit(
        X_train, y_train, 
        epochs=50, 
        batch_size=32, 
        validation_split=0.2, 
        verbose=1 
    )

    # Lógica de Salvamento na pasta raiz
    folder_path = 'models'
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

    save_path = os.path.join(folder_path, 'xss_model_nn.keras')
    model.save(save_path)
    print(f"--- Modelo salvo com sucesso em: {save_path} ---")

    return model, history, X_test, y_test, scaler