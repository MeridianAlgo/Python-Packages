# MeridianAlgo Documentation

This directory contains the documentation for the MeridianAlgo package. Every example in these docs was run against a live install before it was published.

## Documentation files

### index.md

Main documentation homepage with an overview and quick links.

### installation.md

Installation instructions for different platforms and use cases.

### quickstart.md

Quick start guide to get up and running in minutes.

### MODULES.md

Per module guide, what each module is for and a verified snippet for every one of them.

### API_REFERENCE.md

Complete API reference for all modules and functions.

### benchmarks.md

Performance benchmarks and optimization guidelines.

### TEST_RESULTS.md

The full methodology and the complete pass and fail breakdown from the hands on test run.

## API documentation

### api/portfolio_management.md

Documentation for portfolio optimization and management.

- Mean variance optimization
- Risk parity
- Black Litterman model
- Hierarchical risk parity, HRP
- Rebalancing strategies

### api/technical_indicators.md

Documentation for technical analysis.

- Moving averages
- Momentum indicators
- Volatility indicators
- Volume indicators
- Custom indicator creation

## Building documentation

If you have Sphinx installed, you can build the HTML documentation.

```bash
cd docs
pip install -r requirements.txt
sphinx-build -b html . _build
```

## Documentation structure

```
docs/
├── README.md                    # This file
├── index.md                     # Documentation homepage
├── installation.md              # Installation guide
├── quickstart.md                # Quick start tutorial
├── API_REFERENCE.md             # Complete API reference
├── benchmarks.md                # Performance benchmarks
├── MODULES.md                   # Per module guide with verified snippets
├── TEST_RESULTS.md              # Hands on test results
├── api/
│   ├── portfolio_management.md  # Portfolio API docs
│   └── technical_indicators.md  # Technical analysis API docs
└── requirements.txt             # Documentation dependencies
```

Short runnable snippets for every module live in [MODULES.md](MODULES.md) and the [quickstart](quickstart.md).

## Contributing to documentation

When adding new features.

1. Update the relevant API documentation
2. Add examples to demonstrate usage
3. Update the quickstart if it is a core feature
4. Add benchmarks for performance critical code

## Documentation standards

- Use clear, concise language
- Include code examples for all features
- Explain the why, not just the how
- Link to related functions and concepts
- Keep examples self contained and runnable
- Verify every code example against a live install before publishing
