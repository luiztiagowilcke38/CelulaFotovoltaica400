"""
Módulo: malha_espacial.py
Descrição: Geração de malha não uniforme para simulação 1D.
           Refina a malha nas regiões de junção e contato, onde gradientes são altos.
Autor: Luiz Tiago Wilcke
"""

import numpy as np

def gerar_malha_1d(comprimento_total_cm, pontos_juncao, densidade_pontos=500):
    """
    Gera uma malha 1D não uniforme com maior densidade perto das junções.
    
    Args:
        comprimento_total_cm (float): Comprimento total do dispositivo.
        pontos_juncao (list): Lista de posições (cm) onde a malha deve ser refinada (ex: [0.3e-4]).
        densidade_pontos (int): Número aproximado de pontos.
        
    Returns:
        array: Posições dos nós da malha (x).
    """
    # 1. Definir regiões de interesse
    # Início, Fim, e arredores das junções (+- 0.5um)
    pontos_interesse = [0.0, comprimento_total_cm]
    spread = 0.5e-4 # 0.5 micron
    
    for xj in pontos_juncao:
        pontos_interesse.append(max(0.0, xj - spread))
        pontos_interesse.append(xj)
        pontos_interesse.append(min(comprimento_total_cm, xj + spread))
        
    pontos_ord = sorted(list(set(pontos_interesse)))
    
    # 2. Gerar sub-malhas
    # Usar escala logarítmica ou tanh perto das junções?
    # Simples: uniformes refinadas nas zonas de junção, grossas nas zonas neutras.
    # Refinamento: 10nm step perto da junção. 1um longe.
    
    dx_fino = 10e-7 # 10 nm = 1e-6 cm
    dx_grosso = 1e-4 # 1 um = 1e-4 cm
    
    x_nodes = []
    
    # Adicionar o primeiro ponto
    x_nodes.append(0.0)
    current_x = 0.0
    
    while current_x < comprimento_total_cm:
        # Determinar se estamos em zona fina ou grossa
        is_fine = False
        for xj in pontos_juncao:
            if abs(current_x - xj) < spread:
                is_fine = True
                break
        
        # Superfície também precisa ser fina (campo de superfície)
        if current_x < spread or current_x > comprimento_total_cm - spread:
            is_fine = True
            
        step = dx_fino if is_fine else dx_grosso
        
        next_x = current_x + step
        if next_x > comprimento_total_cm:
            next_x = comprimento_total_cm
            
        x_nodes.append(next_x)
        current_x = next_x
        
    return np.array(x_nodes)
