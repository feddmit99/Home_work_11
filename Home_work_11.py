import json
from pathlib import Path
import warnings
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore", category=UserWarning, module="pandas")


def coalesce_duplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
  """Объединяет дублирующиеся по имени столбцы в один Series."""
  if not df.columns.duplicated().any():
    return df

  result = pd.DataFrame(index=df.index)
  for col_name in dict.fromkeys(df.columns):
    same_cols = df.loc[:, df.columns == col_name]
    if same_cols.shape[1] == 1:
      result[col_name] = same_cols.iloc[:, 0]
    else:
      merged = same_cols.iloc[:, 0]
      for idx in range(1, same_cols.shape[1]):
        merged = merged.combine_first(same_cols.iloc[:, idx])
      result[col_name] = merged
  return result


def load_botsv1(json_path: Path) -> pd.DataFrame:
  """Загружает botsv1.json (обычный JSON, массив объектов или JSONL)."""
  if not json_path.exists():
    raise FileNotFoundError(f"Файл не найден: {json_path}")

  try:
    df = pd.read_json(json_path)
  except ValueError:
    try:
      df = pd.read_json(json_path, lines=True)
    except ValueError:
      raw_text = json_path.read_text(encoding="utf-8")
      data = json.loads(raw_text)
      if isinstance(data, dict):
        for key in ("result", "results", "data", "events"):
          if key in data and isinstance(data[key], list):
            df = pd.DataFrame(data[key])
            break
        else:
          df = pd.json_normalize(data)
      elif isinstance(data, list):
        df = pd.json_normalize(data)
      else:
        raise ValueError("Неподдерживаемая структура JSON в botsv1.json")

  if "result" in df.columns and df["result"].apply(lambda x: isinstance(x, dict)).any():
    expanded = pd.json_normalize(df["result"].dropna())
    df = pd.concat([df.drop(columns=["result"]), expanded], axis=1)

  rename_map = {
      "EventCode": "EventID",
      "event_id": "EventID",
      "eventid": "EventID",
      "QueryName": "query",
      "query_name": "query",
      "domain": "query",
      "Timestamp": "_time",
      "timestamp": "_time",
      "time": "_time",
  }
  df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
  df = coalesce_duplicate_columns(df)

  if "_time" in df.columns:
    df["_time"] = pd.to_datetime(df["_time"], errors="coerce", utc=True)

  return df


def split_logs(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
  """Разделяет общий датафрейм botsv1 на WinEventLog и DNS."""
  win_mask = pd.Series(False, index=df.index)
  dns_mask = pd.Series(False, index=df.index)

  for col in ("sourcetype", "source", "log_type", "type"):
    if col in df.columns:
      s = df[col].astype(str)
      win_mask |= s.str.contains("wineventlog|winlogbeat|eventcode", case=False, na=False)
      dns_mask |= s.str.contains(r"\bdns\b|stream:dns|suricata:dns|bro:dns", case=False, na=False)

  if not win_mask.any() and "EventID" in df.columns:
    win_mask = df["EventID"].notna()

  if not dns_mask.any() and "query" in df.columns:
    dns_mask = df["query"].notna()

  return df[win_mask].copy(), df[dns_mask].copy()


def normalize_winevent(df: pd.DataFrame) -> pd.DataFrame:
  """Нормализует датафрейм WinEventLog."""
  df = coalesce_duplicate_columns(df).copy()
  if "EventID" not in df.columns:
    raise KeyError("В данных WinEventLog отсутствует столбец EventID / EventCode.")

  df["EventID"] = (
      df["EventID"]
      .astype(str)
      .str.strip()
      .str.replace(r"\.0$", "", regex=True)
  )
  df = df[df["EventID"].notna() & (~df["EventID"].isin(["", "nan", "None"]))].copy()
  return df


def find_suspicious_winevent(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
  """Находит подозрительные события в WinEventLog и строит топ-10."""
  suspicious_ids = {
      "4625": "Failed Logon (4625)",
      "4672": "Special Privileges Logon (4672)",
      "4720": "User Account Created (4720)",
      "4728": "Member Added to Global Group (4728)",
      "4732": "Member Added to Local Group (4732)",
      "4738": "User Account Changed (4738)",
      "4688": "Process Creation (4688)",
      "4698": "Scheduled Task Created (4698)",
      "7045": "New Service Installed (7045)",
      "1102": "Audit Log Cleared (1102)",
  }

  suspicious = df[df["EventID"].isin(suspicious_ids.keys())].copy()
  suspicious["suspicious_event"] = suspicious["EventID"].map(suspicious_ids)
  suspicious["log_type"] = "WinEventLog"

  top10 = (
      suspicious["suspicious_event"]
      .value_counts()
      .head(10)
      .reset_index(name="count")
  )
  top10["log_type"] = "WinEventLog"
  return suspicious, top10


def normalize_dns(df: pd.DataFrame) -> pd.DataFrame:
  """Нормализует датафрейм DNS-логов."""
  df = coalesce_duplicate_columns(df).copy()
  if "query" not in df.columns:
    raise KeyError("В DNS-логах отсутствует столбец query / QueryName.")

  df["query"] = (
      df["query"]
      .astype(str)
      .str.strip()
      .str.lower()
      .str.rstrip(".")
  )
  df = df[df["query"].notna() & (~df["query"].isin(["", "nan", "none"]))].copy()

  parts = df["query"].str.split(".")
  df["base_domain"] = parts.apply(
      lambda p: ".".join(p[-2:]) if len(p) >= 2 else p[0]
  )
  df["query_len"] = df["query"].str.len()
  df["subdomain_len"] = (
      df["query_len"] - df["base_domain"].str.len() - 1
  ).clip(lower=0)
  return df


def find_suspicious_dns(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
  """Находит подозрительные DNS-запросы и строит топ-10."""
  domain_counts = df["base_domain"].value_counts()
  rare_domains = set(domain_counts[domain_counts <= 3].index)

  is_rare = df["base_domain"].isin(rare_domains)
  is_long_sub = df["subdomain_len"] >= 25

  suspicious = df[is_rare | is_long_sub].copy()

  def label_row(row: pd.Series) -> str:
    if row["subdomain_len"] >= 25:
      short_q = row["query"][:38] + ("..." if len(row["query"]) > 38 else "")
      return f"Long Subdomain: {short_q}"
    return f"Rare Domain: {row['base_domain']}"

  suspicious["suspicious_event"] = suspicious.apply(label_row, axis=1)
  suspicious["log_type"] = "DNS"

  top10 = (
      suspicious["suspicious_event"]
      .value_counts()
      .head(10)
      .reset_index(name="count")
  )
  top10["log_type"] = "DNS"
  return suspicious, top10


def plot_results(
    top_win: pd.DataFrame,
    top_dns: pd.DataFrame,
    output_dir: Path,
) -> None:
  """Строит и сохраняет графики топ-10 подозрительных событий."""
  sns.set_theme(style="whitegrid")

  fig, axes = plt.subplots(1, 2, figsize=(16, 6))

  if not top_win.empty:
    sns.barplot(
        data=top_win,
        x="count",
        y="suspicious_event",
        ax=axes[0],
        palette="Reds_r",
    )
  axes[0].set_title("Top-10 Suspicious WinEventLog Events")
  axes[0].set_xlabel("Event Count")
  axes[0].set_ylabel("")

  if not top_dns.empty:
    sns.barplot(
        data=top_dns,
        x="count",
        y="suspicious_event",
        ax=axes[1],
        palette="Blues_r",
    )
  axes[1].set_title("Top-10 Suspicious DNS Queries")
  axes[1].set_xlabel("Query Count")
  axes[1].set_ylabel("")

  plt.tight_layout()
  plt.savefig(output_dir / "top10_win_and_dns.png", dpi=300)
  plt.close(fig)

  combined = (
      pd.concat([top_win, top_dns], ignore_index=True)
      .sort_values("count", ascending=False)
      .head(10)
  )

  if not combined.empty:
    fig_comb, ax_comb = plt.subplots(figsize=(12, 6))
    sns.barplot(
        data=combined,
        x="count",
        y="suspicious_event",
        hue="log_type",
        dodge=False,
        ax=ax_comb,
    )
    ax_comb.set_title("Combined Top-10 Suspicious Events")
    ax_comb.set_xlabel("Count")
    ax_comb.set_ylabel("")
    ax_comb.legend(title="Log Type")
    plt.tight_layout()
    plt.savefig(output_dir / "top10_combined.png", dpi=300)
    plt.close(fig_comb)


def main() -> None:
  script_dir = Path(__file__).resolve().parent
  botsv1_path = script_dir / "botsv1.json"
  output_dir = script_dir / "outputs"
  output_dir.mkdir(exist_ok=True)

  raw_df = load_botsv1(botsv1_path)
  win_raw, dns_raw = split_logs(raw_df)

  win_clean = normalize_winevent(win_raw)
  dns_clean = normalize_dns(dns_raw)

  win_suspicious, top_win = find_suspicious_winevent(win_clean)
  dns_suspicious, top_dns = find_suspicious_dns(dns_clean)

  print("=== TOP-10 WinEventLog ===")
  print(top_win.to_string(index=False))
  print("\n=== TOP-10 DNS ===")
  print(top_dns.to_string(index=False))

  win_suspicious.to_csv(output_dir / "suspicious_winevent.csv", index=False)
  dns_suspicious.to_csv(output_dir / "suspicious_dns.csv", index=False)
  top_win.to_csv(output_dir / "top10_winevent.csv", index=False)
  top_dns.to_csv(output_dir / "top10_dns.csv", index=False)

  plot_results(top_win, top_dns, output_dir)
  print(f"\nГотово. Результаты сохранены в папку: {output_dir}")


if __name__ == "__main__":
  main()