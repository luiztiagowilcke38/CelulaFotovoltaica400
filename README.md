# Simulação Quântica de Célula Fotovoltaica de Silício

**Autor:** Luiz Tiago Wilcke  
**Versão:** 1.0  
**Data:** 13/02/2026

## Descrição do Projeto

Este projeto implementa uma simulação numérica detalhada de uma célula fotovoltaica de Silício Cristalino (c-Si), incorporando modelos físicos avançados de semicondutores e efeitos quânticos. O simulador resolve as equações fundamentais de transporte de portadores (Poisson + Drift-Diffusion) acopladas com modelos óticos e de recombinação de alta fidelidade.

O código é modularizado em pacotes específicos para garantir extensibilidade e clareza física, totalizando mais de 30 módulos de física computacional.

## Modelos Físicos e Equações

A simulação baseia-se na solução auto-consistente do sistema de equações de semicondutores:

### 1. Estatística de Fermi-Dirac e Densidade de Estados

Para simular corretamente regiões degeneradas (n+ e p+), utilizamos a estatística de Fermi-Dirac completa ao invés da aproximação de Boltzmann.

A densidade de portadores é dada por:

$$ n = N_c F_{1/2}\left(\frac{E_F - E_c}{k_B T}\right) $$

$$ p = N_v F_{1/2}\left(\frac{E_v - E_F}{k_B T}\right) $$

Onde $F_{1/2}(\eta)$ é a Integral de Fermi-Dirac de ordem 1/2, calculada numericamente:

$$ F_{j}(\eta) = \frac{1}{\Gamma(j+1)} \int_{0}^{\infty} \frac{x^j}{e^{x-\eta} + 1} dx $$

### 2. Estreitamento do Bandgap (Bandgap Narrowing - BGN)

Em altas dopagens, o gap de energia do Silício diminui devido a interações multicorpos. Utilizamos o modelo de Slotboom-de Graaff:

$$ \Delta E_g = V_1 \left[ \ln\left(\frac{N_{dop}}{N_0}\right) + \sqrt{\left(\ln\frac{N_{dop}}{N_0}\right)^2 + C} \right] $$

$$ E_{g,eff} = E_{g0}(T) - \Delta E_g $$

### 3. Equação de Poisson Não-Linear

O potencial eletrostático $\psi(x)$ é resolvido via método de Newton-Raphson:

$$ \frac{d}{dx}\left( \epsilon \frac{d\psi}{dx} \right) = -q (p - n + N_d^+ - N_a^-) $$

### 4. Transporte e Continuidade (Drift-Diffusion)

As equações de continuidade para elétrons e buracos são resolvidas usando discretização de Scharfetter-Gummel para garantir estabilidade numérica:

$$ \frac{\partial n}{\partial t} = \frac{1}{q} \frac{\partial J_n}{\partial x} + G_{opt} - R_{tot} = 0 $$

$$ \frac{\partial p}{\partial t} = -\frac{1}{q} \frac{\partial J_p}{\partial x} + G_{opt} - R_{tot} = 0 $$

As densidades de corrente incluem deriva e difusão:

$$ J_n = q \mu_n n \mathcal{E} + q D_n \frac{dn}{dx} $$

$$ J_p = q \mu_p p \mathcal{E} - q D_p \frac{dp}{dx} $$

### 5. Modelos de Mobilidade

Utilizamos a regra de Matthiessen combinando espalhamento por fônons (Lattice) e impurezas ionizadas (Brooks-Herring):

$$ \frac{1}{\mu_{tot}} = \frac{1}{\mu_{rede}(T)} + \frac{1}{\mu_{imp}(N, T)} $$

O termo de impurezas considera a blindagem de Coulomb:

$$ \mu_{imp} \propto \frac{T^{3/2}}{N_I \left[\ln(1+b) - \frac{b}{1+b}\right]} $$

### 6. Geração Óptica e Aprisionamento de Luz

O espectro solar AM1.5G é gerado através da Lei de Planck com atenuação atmosférica. A taxa de geração $G(x)$ considera reflexões internas múltiplas e texturização (Limite de Yablonovitch $4n^2$):

$$ G(x) = \int (1-R(\lambda)) \Phi(\lambda) \alpha(\lambda) \left( e^{-\alpha x} + R_b e^{-\alpha(2W-x)} \right) d\lambda $$

### 7. Tunelamento Quântico

Probabilidade de tunelamento banda-a-banda calculada via aproximação WKB:

$$ T_{WKB} \approx \exp\left( -2 \int_{x_1}^{x_2} |k(x)| dx \right) $$

### 8. Recombinação

Consideramos três mecanismos principais:

**1. Shockley-Read-Hall (SRH):** Assistida por defeitos.

$$ R_{SRH} = \frac{np - n_i^2}{\tau_p(n+n_1) + \tau_n(p+p_1)} $$

**2. Auger:** Colisões de três partículas (dominante em alta injeção).

$$ R_{Auger} = (C_n n + C_p p)(np - n_i^2) $$

**3. Radiativa:** Emissão de fótons.

$$ R_{Rad} = B(np - n_i^2) $$

## Estrutura do Código

Os módulos estão organizados na pasta `simulacao/`:
- `constantes.py`, `silicio_props.py`: Base física.
- `bandas_energia.py`, `densidade_estados.py`, `estatistica_fermi.py`: Estrutura eletrônica.
- `mobilidade_*.py`, `tunelamento_quantico.py`: Transporte microscópico.
- `espectro_solar.py`, `absorcao_optica.py`, `geracao_optica.py`: Óptica.
- `recombinacao_*.py`: Dinâmica de portadores.
- `poisson_solver.py`, `continuidade_*.py`, `solver_sistema.py`: Solvers numéricos.
- `calculo_iv.py`, `calculo_eficiencia.py`: Análise de dispositivo.
- `gerador_graficos.py`: Visualização.

## Como Executar

Para rodar a simulação completa e gerar os gráficos:

```bash
python3 main.py
```

Os resultados serão exibidos no terminal e os gráficos salvos em `graficos/`.

## Resultados Gerados

O simulador gera automaticamente os seguintes gráficos:
1. Diagrama de Bandas em Equilíbrio
2. Densidade de Portadores (n, p)
3. Potencial Eletrostático
4. Campo Elétrico
5. Perfil de Dopagem
6. Taxa de Geração Óptica
7. Curva Característica J-V e P-V
8. Diagrama de Bandas em Curto-Circuito e Voc
9. Taxas de Recombinação (SRH, Auger, Radiativa)
10. Espectro Solar AM1.5G
11. Coeficiente de Absorção do Si
12. Perfis de Corrente Interna

---
Copyright © 2026 Luiz Tiago Wilcke.
