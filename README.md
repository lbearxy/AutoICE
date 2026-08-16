## Environment Setup

### Python Package Installation

You can install the required dependencies by running:
```bash
pip install -r requirements.txt
```

### Frama-C Installation

To use Frama-C `version 31.0`, follow the installation instructions provided [here](https://frama-c.com/fc-versions/gallium.html).

After installing, verify the installation by running:
```bash
frama-c --version
```

### LLM Configuration

Before running the scripts, you need to configure the LLM settings. Update your `config.yaml` with your model, API base, and API key:
```yaml
model: "your-model"
api_base: "your-api-base-url"
api_key: "your-api-key"
```


## Execution Instructions

### Running the Zero-shot Approach

To run the zero-shot approach, execute the following command:
```bash
python baselines/Zero-shot.py --dataset FM-BENCH
```
This will run the baseline zero-shot approach on the `FM-BENCH` dataset.

### Running AutoICE

To execute the AutoICE, configure the hyperparameters as follows:

```bash
python src/AutoICE.py --dataset FM-BENCH --init_population_size 5 --elitism_num 2 --mutate_rate 0.5 --max_generations 5 --max_llm_calls 20
```

This will initialize AutoICE with the given parameters on the `FM-BENCH` dataset and perform the optimization process.

---

### Notes:

* The `--dataset` argument accepts four options: `FM-BENCH`, `FM-ALPACA`, `FM-BENCH-DF`, and `FM-ALPACA-DF`.
* Adjust the parameters (e.g., `init_population_size`, `elitism_num`, etc.) based on your experimental needs.

