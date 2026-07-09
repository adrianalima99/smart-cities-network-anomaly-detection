# Resultados

Cada execução (notebook ou CLI) cria uma subpasta datada:

```
resultados/
└── YYYY-MM-DD_HH-MM-SS/
    ├── run_info.json
    ├── results_fase1.json
    ├── results_multiseed.json   (se multi-seed)
    ├── *.pdf
    └── *.csv
```

Os pesos canônicos ficam em `models/` (não dentro da pasta datada).
A pasta legada `outputs/` não é mais usada pelo pipeline.
