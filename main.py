"""
Módulo: main.py
Descrição: Script principal para execução da simulação da célula fotovoltaica.
           Define a estrutura, realiza a simulação completa e gera os gráficos.
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import time
from simulacao.malha_espacial import gerar_malha_1d
from simulacao.perfil_dopagem import perfil_dopagem_analitico
from simulacao.poisson_solver import resolver_poisson_equilibrio
from simulacao.geracao_optica import calcular_geracao_optica
from simulacao.solver_sistema import resolver_sistema_completo
from simulacao.calculo_iv import calcular_curva_iv
from simulacao.calculo_eficiencia import extrair_parametros_iv
from simulacao.gerador_graficos import gerar_todos_graficos
from simulacao.constantes import JOULE_PARA_EV, CONSTANTE_BOLTZMANN

def main():
    print("=== Simulação Quântica de Célula Fotovoltaica de Silício ===")
    print("Iniciando simulação avançada...")
    start_time = time.time()
    
    # 1. Definição da Estrutura
    print("\n[1/6] Definindo estrutura do dispositivo...")
    W = 200e-4 # 200 micra espessura
    xj = 0.5e-4 # 0.5 micra junção
    pontos_juncao = [xj]
    
    # Malha
    x_nodes = gerar_malha_1d(W, pontos_juncao)
    N = len(x_nodes)
    print(f"Malha gerada com {N} nós.")
    
    # Dopagem (n+ p)
    params_dop = {
        'Nd_surf': 1e19,
        'xj': xj,
        'Na_bulk': 1e16,
        'Na_bsf': 1e19,
        'd_bsf': 2e-4,
        'W': W
    }
    Nd, Na = perfil_dopagem_analitico(x_nodes, parametros=params_dop)
    
    # Temperatura
    T = 300.0 # K
    
    # 2. Solução de Equilíbrio
    print("\n[2/6] Calculando equilíbrio termodinâmico (Poisson)...")
    psi_eq = resolver_poisson_equilibrio(x_nodes, Nd, Na, temperatura=T)
    
    # Calcular n_eq, p_eq
    vt = (CONSTANTE_BOLTZMANN * T) / 1.602e-19
    ni = 1.0e10 # Simplificado para visualização rápida no main, solver usa calculado
    n_eq = ni * np.exp(psi_eq / vt)
    p_eq = ni * np.exp(-psi_eq / vt)
    
    # 3. Geração Óptica
    print("\n[3/6] Calculando geração óptica (AM1.5G + Light Trapping)...")
    G_opt = calcular_geracao_optica(x_nodes, W, temperatura=T)
    print(f"Geração máxima: {np.max(G_opt):.2e} cm^-3 s^-1")
    
    # 4. Simulação IV
    print("\n[4/6] Realizando varredura J-V (Solver Acoplado)...")
    # Tensão de circuito aberto esperada ~ 0.6V - 0.7V
    V, J, P, solutions = calcular_curva_iv(x_nodes, Nd, Na, G_opt, temperatura=T, 
                                         v_start=0.0, v_end=0.75, steps=15)
    
    # 5. Análise de Eficiência
    print("\n[5/6] Extraindo parâmetros de desempenho...")
    params = extrair_parametros_iv(V, J, P)
    print("-" * 30)
    print(f"Voc  = {params['Voc']:.4f} V")
    print(f"Jsc  = {params['Jsc']:.4f} A/cm^2") # Convertendo para mA/cm^2 na display?
    print(f"Jsc  = {params['Jsc']*1000:.2f} mA/cm^2")
    print(f"FF   = {params['FF']:.2f} %")
    print(f"Eta  = {params['Eta']:.2f} %")
    print("-" * 30)
    
    # 6. Geração de Gráficos
    print("\n[6/6] Gerando gráficos solictados...")
    gerar_todos_graficos(x_nodes, (psi_eq, n_eq, p_eq), (V, J, P, solutions), params, G_opt, (Nd, Na))
    
    end_time = time.time()
    print(f"\nSimulação concluída em {end_time - start_time:.2f} segundos.")
    print("Gráficos salvos em: /home/luiztiagow1987/Área de trabalho/CelulaFotovoltaica400/graficos/")

if __name__ == "__main__":
    main()
