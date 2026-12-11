
from pathlib import Path
import warnings
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "students.csv"
OUTPUT_DIR = BASE_DIR / "results"
OBSERVATION_CUTOFF = pd.Timestamp("2026-07-01T00:00:00+03:00")
STALE_OPEN_TASK_HOURS = 40.0
EXTREME_REVIEW_HOURS = 8.0
EXCESSIVE_RETURN_COUNT = 5
WORKDAY_START = 9
WORKDAY_END = 18
EXPECTED_ROLES = {
    "Проверка заявки": "specialist",
    "Согласование руководителем": "manager",
    "Согласование бюджета": "finance",
    "Проверка договора": "legal",
    "Исполнение заявки": "procurement",
    "Доработка заявки": "requester",
    "Внеплановая проверка": "auditor",
}
REQUIRED_COLUMNS = [
    "ProcessInstanceId",
    "EventId",
    "EventIndex",
    "EventType",
    "ActivityId",
    "ActivityName",
    "TaskId",
    "Timestamp",
    "UserId",
    "Role",
    "Status",
    "Result",
    "RequestType",
    "Amount",
    "TemplateVersion",
]
ANOMALY_COLUMNS = [
    "ProcessInstanceId",
    "AnomalyType",
    "Explanation",
]

def load_data():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Не найден исходный файл: {INPUT_FILE}\n"
            "Помести students.csv рядом с analyze.py."
        )

    data = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in data.columns
    ]
    if missing_columns:
        raise ValueError(
            f"В CSV отсутствуют обязательные столбцы: {missing_columns}"
        )

    # Преобразование временных меток
    data["Timestamp"] = pd.to_datetime(
        data["Timestamp"],
        errors="raise",
        utc=True
    )

    data["EventIndex"] = pd.to_numeric(
        data["EventIndex"],
        errors="raise"
    )

    data["Amount"] = pd.to_numeric(
        data["Amount"],
        errors="coerce"
    )

    # Применение установленного момента среза
    cutoff_utc = OBSERVATION_CUTOFF.tz_convert("UTC")
    data = data[data["Timestamp"] <= cutoff_utc].copy()

    print(f"Момент среза: {OBSERVATION_CUTOFF}")
    print(f"Количество событий после фильтрации: {len(data)}")
    print(f"Последнее событие в анализе: {data['Timestamp'].max()}")

    data = data.sort_values(
        ["ProcessInstanceId", "EventIndex"]
    ).reset_index(drop=True)

    return data

def validate_data(data):
    print("\nПРОВЕРКА ДАННЫХ")
    print(f"Количество событий: {len(data)}")
    print(
        "Количество процессов:",
        data["ProcessInstanceId"].nunique()
    )
    print(
        "Полные дубликаты строк:",
        data.duplicated().sum()
    )
    print(
        "Дубликаты EventId:",
        data["EventId"].duplicated().sum()
    )
    duplicate_indexes = data.duplicated(
        subset=["ProcessInstanceId", "EventIndex"]
    ).sum()
    print(
        "Повторяющиеся EventIndex внутри процессов:",
        duplicate_indexes
    )
    print("\nТипы заявок:")
    print(
        data.groupby("RequestType")["ProcessInstanceId"]
        .nunique()
        .to_string()
    )
    if duplicate_indexes:
        warnings.warn(
            "Обнаружены повторяющиеся EventIndex. "
            "Проверь порядок событий."
        )


from datetime import timezone, timedelta

def calculate_working_hours(start, end):
    if pd.isna(start) or pd.isna(end):
        return None

    if end < start:
        return None

    # Рабочий календарь задан в UTC+03:00
    local_tz = timezone(timedelta(hours=3))

    # Приводим временные метки к местному времени
    if start.tzinfo is not None:
        start = start.tz_convert(local_tz)

    if end.tzinfo is not None:
        end = end.tz_convert(local_tz)

    if end < start:
        return None

    if end == start:
        return 0.0

    total_seconds = 0.0

    current_day = start.normalize()
    last_day = end.normalize()

    while current_day <= last_day:
        if current_day.weekday() < 5:
            work_start = current_day.replace(
                hour=WORKDAY_START,
                minute=0,
                second=0
            )

            work_end = current_day.replace(
                hour=WORKDAY_END,
                minute=0,
                second=0
            )

            interval_start = max(start, work_start)
            interval_end = min(end, work_end)

            if interval_end > interval_start:
                total_seconds += (
                    interval_end - interval_start
                ).total_seconds()

        current_day += pd.Timedelta(days=1)

    return round(total_seconds / 3600, 4)

def get_observation_cutoff(data):
    if OBSERVATION_CUTOFF is not None:
        return pd.Timestamp(OBSERVATION_CUTOFF)

    return data["Timestamp"].max()

def reconstruct_tasks(data, cutoff):
    task_events = data[
        data["EventType"].isin(
            ["task_created", "task_completed"]
        )
    ].copy()

    task_events = task_events[
        task_events["TaskId"].notna()
    ]

    tasks = []

    for task_id, group in task_events.groupby("TaskId"):
        group = group.sort_values("EventIndex")

        created = group[
            group["EventType"] == "task_created"
        ]

        completed = group[
            group["EventType"] == "task_completed"
        ]

        if created.empty:
            continue

        create_event = created.iloc[0]

        if not completed.empty:
            complete_event = completed.iloc[-1]
            end_time = complete_event["Timestamp"]
            is_open = False
            result = complete_event["Result"]
            completed_role = complete_event["Role"]
        else:
            end_time = cutoff.tz_convert("UTC")
            is_open = True
            result = None
            completed_role = None

        start_time = create_event["Timestamp"]

        duration = calculate_working_hours(
            start_time,
            end_time
        )

        tasks.append({
            "TaskId": task_id,
            "ProcessInstanceId": create_event["ProcessInstanceId"],
            "ActivityName": create_event["ActivityName"],
            "ActivityId": create_event["ActivityId"],
            "RequestType": create_event["RequestType"],
            "CreatedAt": start_time,
            "CompletedAt": (
                None if is_open else end_time
            ),
            "DurationHours": duration,
            "IsOpen": is_open,
            "Result": result,
            "CompletedRole": completed_role,
        })

    return pd.DataFrame(tasks)

def reconstruct_processes(data):
    processes = []

    for process_id, group in data.groupby("ProcessInstanceId"):
        group = group.sort_values("EventIndex")

        completed_process = group[
            group["EventType"] == "process_completed"
        ]

        process_result = None
        if not completed_process.empty:
            process_result = completed_process.iloc[-1]["Result"]

        task_completed = group[
            group["EventType"] == "task_completed"
        ]

        task_created = group[
            group["EventType"] == "task_created"
        ]

        # Фактически завершённые этапы процесса
        route = task_completed["ActivityName"].tolist()

        manager_events = task_completed[
            task_completed["ActivityName"]
            == "Согласование руководителем"
        ]

        budget_events = task_created[
            task_created["ActivityName"]
            == "Согласование бюджета"
        ]

        execution_created = task_created[
            task_created["ActivityName"]
            == "Исполнение заявки"
        ]

        execution_completed = task_completed[
            task_completed["ActivityName"]
            == "Исполнение заявки"
        ]

        legal_events = task_completed[
            task_completed["ActivityName"]
            == "Проверка договора"
        ]

        return_count = (
            manager_events["Result"] == "return"
        ).sum()

        manager_accepted = (
            manager_events["Result"] == "accept"
        ).any()

        manager_rejected = (
            manager_events["Result"].isin(
                ["reject", "rejected"]
            )
        ).any()

        processes.append({
            "ProcessInstanceId": process_id,
            "RequestType": group["RequestType"].iloc[0],
            "Amount": group["Amount"].iloc[0],
            "TemplateVersion": group["TemplateVersion"].iloc[0],

            "ProcessResult": process_result,
            "IsCompleted": not completed_process.empty,

            "Route": " -> ".join(route),

            "ReturnCount": int(return_count),

            "HasManagerApproval": not manager_events.empty,
            "ManagerAccepted": manager_accepted,
            "ManagerRejected": manager_rejected,

            "HasBudgetTask": not budget_events.empty,

            "HasExecutionActivity": (
                not execution_created.empty
                or not execution_completed.empty
            ),

            "HasExecutionCompleted": (
                not execution_completed.empty
            ),

            "HasLegalCheck": not legal_events.empty,

            "FirstEvent": group["Timestamp"].min(),
            "LastEvent": group["Timestamp"].max(),
        })

    return pd.DataFrame(processes)

def detect_anomalies(data, tasks, processes, cutoff):
    anomalies = []
    def add_anomaly(process_id, anomaly_type, explanation):
        anomalies.append({
            "ProcessInstanceId": process_id,
            "AnomalyType": anomaly_type,
            "Explanation": explanation,
        })
    for _, process in processes.iterrows():
        if (
            process["ProcessResult"] == "fulfilled"
            and not process["HasManagerApproval"]
        ):
            add_anomaly(
                process["ProcessInstanceId"],
                "MISSING_MANAGER_APPROVAL",
                "Процесс успешно завершён, но в журнале "
                "отсутствует событие согласования руководителем. "
                "Необходимо проверить, не выполнялось ли "
                "согласование вне системы."
            )
    manager_tasks = tasks[
        tasks["ActivityName"]
        == "Согласование руководителем"
    ]
    for _, task in manager_tasks.iterrows():
        role = task["CompletedRole"]
        if pd.notna(role) and role != "manager":
            add_anomaly(
                task["ProcessInstanceId"],
                "ROLE_MISMATCH_MANAGER_APPROVAL",
                f"Задача согласования руководителем завершена "
                f"с ролью '{role}', тогда как ожидаемая роль — "
                f"'manager'. Необходимо проверить полномочия "
                f"пользователя и возможное делегирование."
            )
    for process_id, group in data.groupby("ProcessInstanceId"):
        group = group.sort_values("EventIndex")
        budget_created = group[
            (group["ActivityName"] == "Согласование бюджета")
            & (group["EventType"] == "task_created")
        ]
        execution_completed = group[
            (group["ActivityName"] == "Исполнение заявки")
            & (group["EventType"] == "task_completed")
        ]
        if budget_created.empty or execution_completed.empty:
            continue
        first_budget_index = budget_created["EventIndex"].min()
        first_execution_completion = (
            execution_completed["EventIndex"].min()
        )
        if first_execution_completion < first_budget_index:
            add_anomaly(
                process_id,
                "EXECUTION_BEFORE_BUDGET_APPROVAL",
                "Задача исполнения завершена до создания "
                "задачи согласования бюджета. Это нарушает "
                "ожидаемую последовательность контроля."
            )
    for _, process in processes.iterrows():
        count = process["ReturnCount"]
        if count >= EXCESSIVE_RETURN_COUNT:
            add_anomaly(
                process["ProcessInstanceId"],
                "EXCESSIVE_RETURN_CYCLES",
                f"Руководитель вернул заявку на доработку "
                f"{count} раз. Такое количество возвратов "
                f"существенно превышает обычный единичный цикл "
                f"и требует проверки причин."
            )
    review_tasks = tasks[
        (tasks["ActivityName"] == "Проверка заявки")
        & (~tasks["IsOpen"])
    ]
    for _, task in review_tasks.iterrows():
        duration = task["DurationHours"]
        if (
            pd.notna(duration)
            and duration > EXTREME_REVIEW_HOURS
        ):
            add_anomaly(
                task["ProcessInstanceId"],
                "EXTREME_REVIEW_DURATION",
                f"Проверка заявки заняла {duration:.2f} "
                f"рабочих часов. Значение превышает "
                f"аналитический порог "
                f"{EXTREME_REVIEW_HOURS:.2f} часа. "
                f"Это сигнал для проверки, а не доказанное "
                f"нарушение SLA."
            )
    open_manager_tasks = tasks[
        (tasks["ActivityName"] == "Согласование руководителем")
        & (tasks["IsOpen"])
    ]
    for _, task in open_manager_tasks.iterrows():
        duration = task["DurationHours"]
        if (
            pd.notna(duration)
            and duration >= STALE_OPEN_TASK_HOURS
        ):
            add_anomaly(
                task["ProcessInstanceId"],
                "STALE_OPEN_MANAGER_APPROVAL",
                f"На дату среза задача согласования "
                f"руководителем остаётся открытой. "
                f"Нижняя граница ожидания составляет "
                f"{duration:.2f} рабочих часов. "
                f"Необходимо проверить причину задержки."
            )
    result = pd.DataFrame(
        anomalies,
        columns=ANOMALY_COLUMNS
    )
    if not result.empty:
        result = result.drop_duplicates(
            subset=[
                "ProcessInstanceId",
                "AnomalyType"
            ]
        )
        result = result.sort_values(
            ["AnomalyType", "ProcessInstanceId"]
        ).reset_index(drop=True)
    return result

def build_route_summary(processes):
    summary = (
        processes.groupby(
            ["RequestType", "Route"],
            dropna=False
        )
        .size()
        .reset_index(name="ProcessCount")
        .sort_values(
            ["RequestType", "ProcessCount"],
            ascending=[True, False]
        )
    )
    return summary

def build_duration_summary(tasks):
    completed_tasks = tasks[
        (~tasks["IsOpen"])
        & tasks["DurationHours"].notna()
    ]
    if completed_tasks.empty:
        return pd.DataFrame()
    summary = (
        completed_tasks.groupby("ActivityName")["DurationHours"]
        .agg(
            TaskCount="count",
            Mean="mean",
            Median="median",
            P90=lambda x: x.quantile(0.90),
            P95=lambda x: x.quantile(0.95),
            Maximum="max",
        )
        .reset_index()
    )
    numeric_columns = [
        "Mean", "Median", "P90", "P95", "Maximum"
    ]
    summary[numeric_columns] = (
        summary[numeric_columns].round(2)
    )
    return summary.sort_values(
        "Median",
        ascending=False
    )

def save_results(
    anomalies,
    tasks,
    processes,
    route_summary,
    duration_summary,
    cutoff
):
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )
    anomalies[ANOMALY_COLUMNS].to_csv(
        OUTPUT_DIR / "anomalies.csv",
        index=False,
        encoding="utf-8-sig"
    )
    tasks.to_csv(
        OUTPUT_DIR / "task_durations.csv",
        index=False,
        encoding="utf-8-sig"
    )
    processes.to_csv(
        OUTPUT_DIR / "process_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )
    route_summary.to_csv(
        OUTPUT_DIR / "route_frequencies.csv",
        index=False,
        encoding="utf-8-sig"
    )
    duration_summary.to_csv(
        OUTPUT_DIR / "duration_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )
    print("\nРЕЗУЛЬТАТЫ ")
    print(f"Дата среза: {cutoff}")
    print(f"Процессов: {len(processes)}")
    print(f"Задач: {len(tasks)}")
    print(f"Найдено строк аномалий: {len(anomalies)}")
    print(
        "Процессов с хотя бы одной аномалией:",
        anomalies["ProcessInstanceId"].nunique()
        if not anomalies.empty else 0
    )
    if not anomalies.empty:
        print("\nАномалии по категориям:")
        print(
            anomalies.groupby("AnomalyType")
            .size()
            .sort_values(ascending=False)
            .to_string()
        )
    print(f"\nФайлы сохранены в: {OUTPUT_DIR}")

def main():
    print("АНАЛИЗ ЖУРНАЛА ЗАЯВОК НА ЗАКУПКУ")
    print("Компания: Элма")
    data = load_data()
    validate_data(data)
    cutoff = get_observation_cutoff(data)
    print("\nДата среза:", cutoff)
    tasks = reconstruct_tasks(
        data,
        OBSERVATION_CUTOFF
    )
    processes = reconstruct_processes(data)
    anomalies = detect_anomalies(
        data,
        tasks,
        processes,
        cutoff
    )
    route_summary = build_route_summary(
        processes
    )
    duration_summary = build_duration_summary(
        tasks
    )
    save_results(
        anomalies,
        tasks,
        processes,
        route_summary,
        duration_summary,
        cutoff
    )

if __name__ == "__main__":
    main()
