import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind, chi2_contingency
from sklearn.metrics import roc_auc_score


# FC_AD<k>.mat is the k-th AD row of the subject spreadsheet (same for NC).
# verified: MNMI_AD/ANALYSIS/MMSE_SCORE.mat matches the spreadsheet in this order.

ROOT = Path(__file__).resolve().parent.parent
SUBJECT_FILE = ROOT / "data" / "raw" / "MNMI_AD" / "SUBJECT" / "MNMI_SUBJECT_INFO.xlsx"
RESULTS_DIR = ROOT / "results"
AGE_GROUPS = [(0, 70, "under 70"), (70, 80, "70-79"), (80, 200, "80 and over")]


def load_subjects():
    table = pd.read_excel(SUBJECT_FILE)
    rows = []
    for group in ["NC", "AD"]:
        people = table[table["DX"] == group].reset_index(drop=True)
        for number, person in people.iterrows():
            rows.append({
                "file": f"FC_{group}{number + 1}.mat",
                "group": group,
                "age": int(person["AGE"]),
                "sex": person["SEX"],
                "mmse": person["MMSE"],
            })
    return pd.DataFrame(rows)


def age_group(age):
    for low, high, name in AGE_GROUPS:
        if low <= age < high:
            return name


def balance_check(subjects):
    print("Are the AD and NC groups balanced?")
    for group in ["NC", "AD"]:
        g = subjects[subjects.group == group]
        print(f"  {group}: age {g.age.mean():.1f} ± {g.age.std():.1f} "
              f"(range {g.age.min()}-{g.age.max()}), "
              f"{(g.sex == 'M').sum()} men / {(g.sex == 'F').sum()} women, "
              f"MMSE {g.mmse.mean():.1f}")
    p_age = ttest_ind(subjects[subjects.group == "NC"].age,
                      subjects[subjects.group == "AD"].age).pvalue
    p_sex = chi2_contingency(pd.crosstab(subjects.group, subjects.sex))[1]
    print(f"  age difference between groups: p = {p_age:.2f} "
          f"({'no real difference' if p_age > 0.05 else 'different'})")
    print(f"  sex difference between groups: p = {p_sex:.2f} "
          f"({'no real difference' if p_sex > 0.05 else 'different'})")


def subgroup_report(name, subjects):
    with open(RESULTS_DIR / f"{name}.json") as file:
        result = json.load(file)
    if "predictions" not in result:
        print(f"\n{name} has no saved predictions. Rerun it with the latest train.py.")
        return

    predictions = pd.DataFrame(result["predictions"]).merge(subjects, on="file")
    predictions["correct"] = predictions.prediction == predictions.label
    predictions["age_group"] = predictions.age.apply(age_group)

    print(f"\n{name}: results by subgroup "
          f"(every person is tested once per repeat; numbers average over repeats)")

    def show(label, part):
        accuracy = part.correct.mean()
        has_both = part.label.nunique() == 2
        auc = roc_auc_score(part.label, part.ad_probability) if has_both else float("nan")
        people = part.file.nunique()
        n_ad = part[part.label == 1].file.nunique()
        print(f"  {label:12s} {people:3d} people ({n_ad} AD) | "
              f"accuracy {accuracy * 100:5.1f}% | AUC {auc:.2f}")

    show("everyone", predictions)
    print("  by sex:")
    for sex, label in [("M", "men"), ("F", "women")]:
        show(label, predictions[predictions.sex == sex])
    print("  by age:")
    for _, _, group in AGE_GROUPS:
        show(group, predictions[predictions.age_group == group])

    # check whether the predicted AD score tracks age within each group
    per_person = predictions.groupby("file").agg(
        ad_probability=("ad_probability", "mean"), age=("age", "first"),
        label=("label", "first"))
    for label, group in [(0, "NC"), (1, "AD")]:
        part = per_person[per_person.label == label]
        r = np.corrcoef(part.age, part.ad_probability)[0, 1]
        print(f"  within {group}: correlation between age and predicted AD score r = {r:+.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiments", nargs="*", default=["four_graphs_gin_median"],
                        help="result names (file names in results/ without .json)")
    args = parser.parse_args()

    subjects = load_subjects()
    balance_check(subjects)
    for name in args.experiments:
        subgroup_report(name, subjects)
