# Exploring point-by-point tennis records

This is the exploratory part of the tennis work. The unit of observation changes between points, games and sets. Start with the [data reader](scoping_analysis/core/data_handler.py) to see how those units are formed, then select one block of questions.

```sh
python -m pip install -r scoping_analysis/requirements.txt
python -m scoping_analysis.run_analysis --base-dir /path/to/points --rq-blocks rq1_3 --output-dir scoping_analysis/output
```

The input folder should contain tournament files ending in `-points.csv`. The other question blocks are [4–6](scoping_analysis/research_questions/rq4_rq6.py) and [7–10](scoping_analysis/research_questions/rq7_rq10.py). The [settings](scoping_analysis/config.py) include the random seed, sample cap and bootstrap count.

Treat these comparisons as hypothesis generation. For the separate test of whether a break changes the next hold forecast, see the [chronological study](https://github.com/mattgrant10/symbinterview/tree/refactor/cli-readme/studies).
