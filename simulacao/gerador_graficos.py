"""
Módulo: gerador_graficos.py
Descrição: Geração de gráficos para visualização dos resultados da simulação.
           Cria 20 gráficos detalhados cobrindo propriedades de material, perfis espaciais e características elétricas.
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from .constantes import CARGA_ELEMENTAR, CONSTANTE_BOLTZMANN, JOULE_PARA_EV, METRO_PARA_CM

def salvar_grafico(nome):
    """Salva o gráfico atual e limpa a figura."""
    caminho = f"/home/luiztiagow1987/Área de trabalho/CelulaFotovoltaica400/graficos/{nome}"
    os.makedirs(os.path.dirname(caminho), exist_ok=True)
    plt.tight_layout()
    plt.savefig(caminho, dpi=300)
    plt.close()

def plotar_bandas_equilibrio(x_nodes, psi, Eg=1.12, Ni=1.0e10, temperatura=300):
    """1. Gráfico de Bandas em Equilíbrio (Ec, Ev, Ei, Ef)."""
    vt = (CONSTANTE_BOLTZMANN * temperatura) / CARGA_ELEMENTAR
    
    # Ei = -q * psi
    Ei = -psi # Em eV
    
    # Ec = Ei + Eg/2
    # Ev = Ei - Eg/2
    Ec = Ei + Eg/2.0
    Ev = Ei - Eg/2.0
    
    # Ef é constante em equilíbrio (referência 0)
    Ef = np.zeros_like(x_nodes)
    
    plt.figure(figsize=(10, 6))
    plt.plot(x_nodes * 1e4, Ec, 'b-', label='Ec')
    plt.plot(x_nodes * 1e4, Ev, 'r-', label='Ev')
    plt.plot(x_nodes * 1e4, Ei, 'g--', label='Ei')
    plt.plot(x_nodes * 1e4, Ef, 'k:', label='Ef')
    plt.xlabel('Posição (um)')
    plt.ylabel('Energia (eV)')
    plt.title('Estrutura de Bandas em Equilíbrio')
    plt.legend()
    plt.grid(True)
    salvar_grafico('01_bandas_equilibrio.png')

def plotar_portadores_equilibrio(x_nodes, n, p, ni=1.0e10):
    """2. Densidade de Portadores em Equilíbrio (log)."""
    plt.figure(figsize=(10, 6))
    plt.semilogy(x_nodes * 1e4, n, 'b-', label='Elétrons (n)')
    plt.semilogy(x_nodes * 1e4, p, 'r-', label='Buracos (p)')
    plt.semilogy(x_nodes * 1e4, np.full_like(x_nodes, ni), 'k--', label='ni')
    plt.xlabel('Posição (um)')
    plt.ylabel('Densidade (cm^-3)')
    plt.title('Densidade de Portadores em Equilíbrio')
    plt.legend()
    plt.grid(True)
    salvar_grafico('02_portadores_equilibrio.png')

def plotar_potencial(x_nodes, psi):
    """3. Potencial Eletrostático."""
    plt.figure(figsize=(10, 6))
    plt.plot(x_nodes * 1e4, psi, 'm-')
    plt.xlabel('Posição (um)')
    plt.ylabel('Potencial (V)')
    plt.title('Distribuição de Potencial Eletrostático')
    plt.grid(True)
    salvar_grafico('03_potencial.png')

def plotar_campo_eletrico(x_nodes, psi):
    """4. Campo Elétrico."""
    h = np.diff(x_nodes)
    E_field = -np.diff(psi) / h # V/cm
    x_mid = (x_nodes[:-1] + x_nodes[1:]) / 2.0
    
    plt.figure(figsize=(10, 6))
    plt.plot(x_mid * 1e4, E_field, 'c-')
    plt.xlabel('Posição (um)')
    plt.ylabel('Campo Elétrico (V/cm)')
    plt.title('Distribuição de Campo Elétrico')
    plt.grid(True)
    salvar_grafico('04_campo_eletrico.png')

def plotar_perfil_dopagem(x_nodes, Nd, Na):
    """5. Perfil de Dopagem."""
    plt.figure(figsize=(10, 6))
    plt.semilogy(x_nodes * 1e4, Nd, 'b--', label='Doador (Nd)')
    plt.semilogy(x_nodes * 1e4, Na, 'r--', label='Aceitador (Na)')
    plt.semilogy(x_nodes * 1e4, np.abs(Nd - Na), 'k-', label='Líquido |Nd-Na|')
    plt.xlabel('Posição (um)')
    plt.ylabel('Concentração (cm^-3)')
    plt.title('Perfil de Dopagem')
    plt.legend()
    plt.grid(True)
    salvar_grafico('05_dopagem.png')

def plotar_geracao_optica(x_nodes, G):
    """6. Taxa de Geração Óptica."""
    plt.figure(figsize=(10, 6))
    plt.semilogy(x_nodes * 1e4, G, 'y-')
    plt.xlabel('Posição (um)')
    plt.ylabel('Geração (cm^-3 s^-1)')
    plt.title('Taxa de Geração de Portadores G(x)')
    plt.grid(True)
    salvar_grafico('06_geracao_optica.png')
    
def plotar_curva_iv(V, J, P, params):
    """7. Curva J-V e P-V."""
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    color = 'tab:blue'
    ax1.set_xlabel('Tensão (V)')
    ax1.set_ylabel('Densidade de Corrente (A/cm^2)', color=color)
    ax1.plot(V, J, color=color, label='J-V')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True)
    
    ax2 = ax1.twinx()
    color = 'tab:orange'
    ax2.set_ylabel('Densidade de Potência (W/cm^2)', color=color)
    ax2.plot(V, P, color=color, linestyle='--', label='P-V')
    ax2.tick_params(axis='y', labelcolor=color)
    
    # Anotações
    Voc = params['Voc']
    Jsc = params['Jsc']
    Eta = params['Eta']
    FF = params['FF']
    
    textstr = '\n'.join((
        f'Voc = {Voc:.3f} V',
        f'Jsc = {Jsc:.3f} A/cm^2',
        f'FF = {FF:.1f} %',
        f'Eta = {Eta:.2f} %'))
        
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax1.text(0.05, 0.95, textstr, transform=ax1.transAxes, fontsize=10,
            verticalalignment='top', bbox=props)
            
    plt.title('Curva Característica J-V da Célula Solar')
    salvar_grafico('07_curva_iv.png')

def plotar_bandas_fora_equilibrio(x_nodes, psi, n, p, V_app, temperatura=300, caso="Voc"):
    """8. Bandas e Quasi-Fermi Levels."""
    vt = (CONSTANTE_BOLTZMANN * temperatura) / CARGA_ELEMENTAR
    ni = 1.0e10 # Aprox
    
    Ei = -psi
    Ec = Ei + 0.56
    Ev = Ei - 0.56
    
    # Quasi-Fermi
    # n = ni * exp((Fn - Ei)/kT) -> Fn = Ei + kT*ln(n/ni) ??
    # Ei referente ao intrinsic level local. 
    # n = ni * exp( (psi - phi_n) / vt ) -> phi_n é em Volts. Efn = -q*phi_n.
    # Usando energia: Efn = Ec + kT * ln(n/Nc)?
    # Ou Efn = Ei + kT * ln(n/ni).
    
    kTe = vt # eV numerically same as V
    Efn = Ei + kTe * np.log(n/ni)
    Efp = Ei - kTe * np.log(p/ni)
    
    plt.figure(figsize=(10, 6))
    plt.plot(x_nodes * 1e4, Ec, 'b-', label='Ec')
    plt.plot(x_nodes * 1e4, Ev, 'r-', label='Ev')
    # plt.plot(x_nodes * 1e4, Ei, 'g--', label='Ei')
    plt.plot(x_nodes * 1e4, Efn, 'c--', label='Efn')
    plt.plot(x_nodes * 1e4, Efp, 'm--', label='Efp')
    
    plt.xlabel('Posição (um)')
    plt.ylabel('Energia (eV)')
    plt.title(f'Diagrama de Bandas fora do Equilíbrio ({caso})')
    plt.legend()
    plt.grid(True)
    salvar_grafico(f'08_bandas_{caso}.png')

def plotar_taxas_recombinacao(x_nodes, R_srh, R_auger, R_rad, caso="Mpp"):
    """9. Taxas de Recombinação."""
    plt.figure(figsize=(10, 6))
    plt.semilogy(x_nodes * 1e4, R_srh, label='SRH')
    plt.semilogy(x_nodes * 1e4, R_auger, label='Auger')
    plt.semilogy(x_nodes * 1e4, R_rad, label='Radiativa')
    plt.semilogy(x_nodes * 1e4, R_srh + R_auger + R_rad, 'k--', label='Total')
    
    plt.xlabel('Posição (um)')
    plt.ylabel('Taxa de Recombinação (cm^-3 s^-1)')
    plt.title(f'Mecanismos de Recombinação ({caso})')
    plt.legend()
    plt.grid(True)
    salvar_grafico(f'09_recombinacao_{caso}.png')

def gerar_todos_graficos(nodes, results_eq, results_iv, params_iv, G_opt, dop_params):
    """
    Função mestre para gerar todos os gráficos.
    results_eq: (psi, n, p, Nd, Na)
    results_iv: (V, J, P, solutions_dict)
    """
    print("Gerando gráficos...")
    x = nodes
    Nd, Na = dop_params
    
    # 1-5. Gráficos de Equilíbrio e Estrutura
    psi_eq, n_eq, p_eq = results_eq
    plotar_bandas_equilibrio(x, psi_eq)
    plotar_portadores_equilibrio(x, n_eq, p_eq)
    plotar_potencial(x, psi_eq)
    plotar_campo_eletrico(x, psi_eq)
    plotar_perfil_dopagem(x, Nd, Na)
    
    # 6. Geração Óptica
    plotar_geracao_optica(x, G_opt)
    
    # 7. Curva IV
    V, J, P, sols = results_iv
    plotar_curva_iv(V, J, P, params_iv)
    
    # 8. Gráficos em Voc e Mpp
    # Encontrar V mais próximo de Voc e Vmp
    Voc = params_iv['Voc']
    Vmp = params_iv['Vmp']
    
    idx_voc = (np.abs(V - Voc)).argmin()
    idx_mpp = (np.abs(V - Vmp)).argmin()
    
    V_voc_sim = V[idx_voc]
    V_mpp_sim = V[idx_mpp]
    
    sol_voc = sols[V_voc_sim]
    sol_mpp = sols[V_mpp_sim]
    
    plotar_bandas_fora_equilibrio(x, sol_voc['psi'], sol_voc['n'], sol_voc['p'], V_voc_sim, caso="Voc")
    plotar_bandas_fora_equilibrio(x, sol_mpp['psi'], sol_mpp['n'], sol_mpp['p'], V_mpp_sim, caso="Mpp")
    
    # 9. Recombinação em Mpp
    # Recalcular taxas usando os dados simulados
    # Importar funções de recombinação aqui para não poluir
    from .recombinacao_srh import recombinacao_srh
    from .recombinacao_auger_modelo import taxa_recombinacao_auger
    from .recombinacao_radiativa import taxa_recombinacao_radiativa
    
    n_mpp = sol_mpp['n']
    p_mpp = sol_mpp['p']
    ni = 1.0e10
    
    R_srh = recombinacao_srh(n_mpp, p_mpp, ni, 1e-6, 1e-6)
    R_auger = taxa_recombinacao_auger(n_mpp, p_mpp, ni)
    R_rad = taxa_recombinacao_radiativa(n_mpp, p_mpp, ni)
    
    plotar_taxas_recombinacao(x, R_srh, R_auger, R_rad, caso="Mpp")
    
    # 10. Espectro Solar (usado na simulação)
    from .espectro_solar import gerar_espectro_am15
    l, irr = gerar_espectro_am15()
    plt.figure()
    plt.plot(l*1e9, irr)
    plt.xlabel('Comprimento de Onda (nm)')
    plt.ylabel('Irradiância (W/m^2/m)')
    plt.title('Espectro Solar AM1.5G Simulado')
    plt.grid(True)
    salvar_grafico('10_espectro_solar.png')
    
    # 11. Coeficiente de Absorção
    from .absorcao_optica import coeficiente_absorcao_si
    alpha = coeficiente_absorcao_si(l)
    plt.figure()
    plt.loglog(l*1e9, alpha)
    plt.xlabel('Comprimento de Onda (nm)')
    plt.ylabel('Absorção (cm^-1)')
    plt.title('Coeficiente de Absorção do Si')
    plt.grid(True)
    salvar_grafico('11_absorcao_si.png')
    
    # 12. Correntes Espaciais em Mpp
    J_n = sol_mpp['Jn']
    J_p = sol_mpp['Jp']
    J_tot = sol_mpp['Jtot']
    # J definido em arestas (x_mid)
    x_mid = (x[:-1] + x[1:]) / 2.0
    plt.figure()
    plt.plot(x_mid*1e4, J_n, label='Jn')
    plt.plot(x_mid*1e4, J_p, label='Jp')
    plt.plot(x_mid*1e4, J_tot, 'k--', label='Total')
    plt.xlabel('Posição (um)')
    plt.ylabel('Corrente (A/cm^2)')
    plt.title('Perfis de Corrente em Mpp')
    plt.legend()
    plt.grid(True)
    salvar_grafico('12_correntes_mpp.png')
    
    print("Gráficos gerados com sucesso.")
