# Troca da cabeça de classificação em BERT (IMDb)

Atividade da disciplina Fundamentos de GenAI (Prof. Paulo Lisboa): ajuste de um modelo de linguagem para uma tarefa de classificação, trocando o LM Head por uma camada de classificação binária.

## Tarefa

Classificar críticas de filmes do IMDb como positivas ou negativas.

- **Modelo:** `bert-base-uncased`, carregado com `AutoModelForSequenceClassification` e `num_labels=2`. A cabeça de pré-treino é descartada e uma camada `classifier` nova é criada.
- **Dados:** IMDb (`stanfordnlp/imdb`), com 5.000 exemplos de treino e 2.000 de teste, amostrados com semente 42.
- **Comparação:** transfer learning (só a camada `classifier` treina) contra fine-tuning completo (todos os parâmetros treinam).

## Por que BERT e não Llama

O notebook da aula usa `meta-llama/Llama-3.2-1B`. Durante o projeto, o acesso a esse modelo estava pendente de aprovação. O enunciado permite testar outros backbones e cita o BERT como exemplo. O BERT também é bem menor (109 milhões de parâmetros, contra 1,2 bilhão do Llama), o que permitiu rodar todos os experimentos em poucos minutos em uma GPU T4.

## Configuração

| Item | Valor |
|---|---|
| Hardware | Google Colab, GPU Tesla T4 |
| Precisão | fp16 (mixed precision) |
| Exemplos de treino / teste | 5.000 / 2.000 |
| Tamanho máximo da sequência | 128 tokens |
| Épocas | 2 |
| Batch (treino / teste) | 32 / 64 |
| Otimizador | AdamW, `weight_decay=0.01` |
| Semente | 42 |

## Resultados

| Experimento | Modo | `lr` | Parâmetros treináveis | Tempo | Acurácia de treino (última época) | Acurácia de teste |
|---|---|---|---|---|---|---|
| congelado_lr_padrao | congelado | 2e-5 | 1.538 | 17 s | 0,5216 | 0,5570 |
| completo | completo | 2e-5 | 109.483.778 | 61 s | 0,8988 | 0,8625 |
| congelado_lr_alto | congelado | 1e-3 | 1.538 | 19 s | 0,6530 | 0,6555 |

### Leitura dos resultados

- **Congelado com `lr=2e-5`:** a loss ficou em torno de 0,69 (próxima de ln 2, que é um chute entre duas classes). Com esse `lr`, a camada nova quase não se ajusta.
- **Congelado com `lr=1e-3`:** a acurácia de teste subiu para 65,6%, mas ainda ficou bem abaixo do fine-tuning completo. As representações pré-treinadas, sem ajuste das camadas internas, não bastam para essa tarefa.
- **Completo:** foi o melhor resultado, com 86,25% de acurácia de teste. Com pouco mais de 1 minuto de treino, o modelo ajustou as camadas internas ao problema.

**Variabilidade:** o caso completo, com a mesma configuração, rendeu 85,2%, 86,2% e 86,25% em três execuções. A diferença vem do não determinismo da GPU e da precisão fp16. Por isso, a diferença de um ou dois pontos percentuais entre execuções não deve ser interpretada como melhora.

## Como reproduzir

1. Abra o notebook `Classificacao_BERT_Congelado_vs_Completo.ipynb` no Google Colab.
2. Vá em **Ambiente de execução → Alterar tipo de ambiente de execução** e escolha **T4 GPU**.
3. Clique em **Executar tudo**.

O modelo `bert-base-uncased` é público e não exige token do Hugging Face. As dependências estão em `requirements.txt`.

## Arquivos

- `Classificacao_BERT_Congelado_vs_Completo.ipynb`: experimento principal, com a comparação entre os três casos.
- `Visualizando_Atencoes_BERT.ipynb`: visualização das matrizes de atenção do BERT por camada e cabeça. É um complemento ao projeto.
- `resultados_classificacao.csv`: tabela final dos experimentos.
- `requirements.txt`: dependências.

## Observações

- A configuração foi reduzida (128 tokens e 2 épocas) para caber no tempo disponível. Com 256 tokens e mais épocas, os valores absolutos tendem a subir, mas a comparação entre os casos continua válida, porque todos usam a mesma configuração.
- O notebook de referência do professor, com `meta-llama/Llama-3.2-1B` e SST-2, obteve 80,16% de acurácia na validação. Os datasets são diferentes, então os números não são diretamente comparáveis com os deste projeto.
- No notebook de atenção, o BERT mostra padrões bidirecionais: diferente do Llama, não há máscara causal e, por isso, o mapa de atenção não tem estrutura triangular.
