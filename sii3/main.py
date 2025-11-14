"""
Fuzzy управление системой водоснабжения здания:
- онтология/база знаний (в памяти + опциональная выгрузка в Neo4j)
- нечёткий регулятор (Мамдани) с дефаззификацией (центроид)
- дискретный симулятор здания (давление/потоки по этажам)
Автор: ...

Зависимости: стандартная библиотека Python; neo4j (опционально).
"""

from __future__ import annotations
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional

# --------------------------
# 0. Опциональная поддержка Neo4j
# --------------------------
try:
    from neo4j import GraphDatabase  # pip install neo4j
except Exception:
    GraphDatabase = None  # код останется работоспособным без Neo4j


# --------------------------
# 1. Нечёткие принадлежности
# --------------------------
def tri_mf(x: float, a: float, b: float, c: float) -> float:
    if a == b and b == c:
        return 1.0 if x == a else 0.0
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    if x < b:
        return (x - a) / (b - a) if b != a else 0.0
    return (c - x) / (c - b) if c != b else 0.0

def trap_mf(x: float, a: float, b: float, c: float, d: float) -> float:
    if a == b and b == c and c == d:
        return 1.0 if x == a else 0.0
    if x <= a or x >= d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if a < x < b:
        return (x - a) / (b - a) if b != a else 0.0
    return (d - x) / (d - c) if d != c else 0.0


@dataclass
class LinguisticTerm:
    name: str
    kind: str  # 'tri'|'trap'
    params: Tuple[float, ...]
    def mu(self, x: float) -> float:
        return tri_mf(x, *self.params) if self.kind == 'tri' else trap_mf(x, *self.params)


@dataclass
class Variable:
    name: str
    vtype: str  # 'input'|'output'
    domain: Tuple[float, float]
    terms: Dict[str, LinguisticTerm] = field(default_factory=dict)
    def add_term(self, term: LinguisticTerm):
        self.terms[term.name] = term


@dataclass
class Rule:
    name: str
    antecedents: List[Tuple[str, str]]  # [(var, term), ...]
    consequents: List[Tuple[str, str]]  # [(var, term), ...]
    connective: str = 'AND'  # 'AND'|'OR'
    weight: float = 1.0      # salience (0..1..>1)
    priority: int = 0        # при равной значимости, больше — важнее


# --------------------------
# 2. База знаний и онтология
# --------------------------
class KnowledgeBase:
    def __init__(self):
        self.variables: Dict[str, Variable] = {}
        self.rules: List[Rule] = []

    def add_variable(self, var: Variable):
        self.variables[var.name] = var

    def add_rule(self, rule: Rule):
        self.rules.append(rule)

    # Опциональная выгрузка в Neo4j
    def export_to_neo4j(self, uri: str, user: str, password: str, wipe: bool = True):
        if GraphDatabase is None:
            print("Neo4j driver not available; skipping export.")
            return
        driver = GraphDatabase.driver(uri, auth=(user, password))
        with driver.session() as sess:
            if wipe:
                sess.run("MATCH (n) DETACH DELETE n")
            # Переменные и термы
            for v in self.variables.values():
                sess.run("""
                    MERGE (var:Variable {name:$name})
                    SET var.type=$vtype, var.domain_min=$dmin, var.domain_max=$dmax
                """, name=v.name, vtype=v.vtype, dmin=v.domain[0], dmax=v.domain[1])
                for t in v.terms.values():
                    sess.run("""
                        MATCH (var:Variable {name:$vname})
                        MERGE (term:LinguisticTerm {name:$tname, var:$vname})
                        SET term.kind=$kind, term.params=$params
                        MERGE (var)-[:HAS_TERM]->(term)
                    """, vname=v.name, tname=t.name, kind=t.kind, params=list(t.params))

            # Правила
            for r in self.rules:
                sess.run("""
                    MERGE (rule:Rule {name:$rname})
                    SET rule.connective=$conn, rule.weight=$w, rule.priority=$p
                """, rname=r.name, conn=r.connective, w=r.weight, p=r.priority)
                # Antecedents
                for (vname, tname) in r.antecedents:
                    sess.run("""
                        MATCH (rule:Rule {name:$rname})
                        MATCH (term:LinguisticTerm {name:$tname, var:$vname})
                        MERGE (rule)-[:IF]->(term)
                    """, rname=r.name, vname=vname, tname=tname)
                # Consequents
                for (vname, tname) in r.consequents:
                    sess.run("""
                        MATCH (rule:Rule {name:$rname})
                        MATCH (term:LinguisticTerm {name:$tname, var:$vname})
                        MERGE (rule)-[:THEN]->(term)
                    """, rname=r.name, vname=vname, tname=tname)
        driver.close()
        print("Ontology and rules exported to Neo4j.")


# --------------------------
# 3. Машина нечёткого вывода (Мамдани)
# --------------------------
class FuzzyEngine:
    def __init__(self, kb: KnowledgeBase, grid_points: int = 201):
        self.kb = kb
        self.grid_points = grid_points  # для дефаззификации

    def infer(self, inputs: Dict[str, float]) -> Dict[str, float]:
        # Подготовка контейнеров для агрегированных выходов
        out_vars = {name: v for name, v in self.kb.variables.items() if v.vtype == 'output'}
        agg: Dict[str, List[Tuple[List[float], List[float]]]] = {name: [] for name in out_vars.keys()}

        # Сортировка правил по приоритету (более высокий — раньше)
        rules_sorted = sorted(self.kb.rules, key=lambda r: r.priority, reverse=True)

        # Предварительный расчёт принадлежностей входов
        mu_cache: Dict[Tuple[str, str], float] = {}
        for vname, v in self.kb.variables.items():
            if v.vtype != 'input':
                continue
            x = float(inputs.get(vname, (v.domain[0] + v.domain[1]) / 2.0))
            for tname, term in v.terms.items():
                mu_cache[(vname, tname)] = term.mu(x)

        # Применение правил
        for r in rules_sorted:
            ant_values = [mu_cache[(vn, tn)] for (vn, tn) in r.antecedents]
            if not ant_values:
                continue
            firing = (min(ant_values) if r.connective.upper() == 'AND' else max(ant_values)) * r.weight
            firing = max(0.0, min(1.0, firing))  # нормировка
            if firing <= 0.0:
                continue

            # Для каждого выхода формируем усечение соответствующего терма
            for (vname, tname) in r.consequents:
                v = self.kb.variables[vname]
                term = v.terms[tname]
                xs = [v.domain[0] + i * (v.domain[1] - v.domain[0]) / (self.grid_points - 1)
                      for i in range(self.grid_points)]
                mus = [min(firing, term.mu(x)) for x in xs]
                agg[vname].append((xs, mus))

        # Агрегирование (max) и дефаззификация (центроид)
        outputs: Dict[str, float] = {}
        for vname, patches in agg.items():
            v = self.kb.variables[vname]
            if not patches:
                # fallback: центр домена
                outputs[vname] = sum(v.domain) / 2.0
                continue
            xs = [v.domain[0] + i * (v.domain[1] - v.domain[0]) / (self.grid_points - 1)
                  for i in range(self.grid_points)]
            mu_agg = [0.0] * self.grid_points
            for (_, mus) in patches:
                for i in range(self.grid_points):
                    mu_agg[i] = max(mu_agg[i], mus[i])
            num = sum(x * mu for x, mu in zip(xs, mu_agg))
            den = sum(mu_agg)
            outputs[vname] = (num / den) if den > 1e-9 else sum(v.domain) / 2.0
        return outputs


# --------------------------
# 4. Построение БЗ для водоснабжения
# --------------------------
def build_water_kb() -> KnowledgeBase:
    kb = KnowledgeBase()

    # Входы
    v_e = Variable('pressure_error_top', 'input', (-2.0, 2.0))
    v_e.add_term(LinguisticTerm('NB', 'trap', (-2.0, -2.0, -1.2, -0.6)))
    v_e.add_term(LinguisticTerm('NS', 'tri',  (-1.0, -0.5, 0.0)))
    v_e.add_term(LinguisticTerm('Z',  'tri',  (-0.2, 0.0, 0.2)))
    v_e.add_term(LinguisticTerm('PS', 'tri',  (0.0, 0.5, 1.0)))
    v_e.add_term(LinguisticTerm('PB', 'trap', (0.6, 1.2, 2.0, 2.0)))
    kb.add_variable(v_e)

    v_d = Variable('demand_total', 'input', (0.0, 1.0))
    v_d.add_term(LinguisticTerm('LOW',  'trap', (0.0, 0.0, 0.2, 0.4)))
    v_d.add_term(LinguisticTerm('MED',  'tri',  (0.3, 0.5, 0.7)))
    v_d.add_term(LinguisticTerm('HIGH', 'trap', (0.6, 0.8, 1.0, 1.0)))
    kb.add_variable(v_d)

    v_u = Variable('upper_share', 'input', (0.0, 1.0))
    v_u.add_term(LinguisticTerm('LOW',  'trap', (0.0, 0.0, 0.25, 0.4)))
    v_u.add_term(LinguisticTerm('MED',  'tri',  (0.3, 0.5, 0.7)))
    v_u.add_term(LinguisticTerm('HIGH', 'trap', (0.6, 0.75, 1.0, 1.0)))
    kb.add_variable(v_u)

    v_l = Variable('tank_level', 'input', (0.0, 100.0))
    v_l.add_term(LinguisticTerm('LOW',  'trap', (0.0, 0.0, 20.0, 40.0)))
    v_l.add_term(LinguisticTerm('OK',   'tri',  (30.0, 60.0, 80.0)))
    v_l.add_term(LinguisticTerm('HIGH', 'trap', (70.0, 90.0, 100.0, 100.0)))
    kb.add_variable(v_l)

    # Выходы
    o_p = Variable('pump_speed_cmd', 'output', (0.0, 1.0))
    o_p.add_term(LinguisticTerm('LOW',  'trap', (0.0, 0.0, 0.2, 0.4)))
    o_p.add_term(LinguisticTerm('MED',  'tri',  (0.3, 0.5, 0.7)))
    o_p.add_term(LinguisticTerm('HIGH', 'trap', (0.6, 0.8, 1.0, 1.0)))
    kb.add_variable(o_p)

    o_v = Variable('valve_bias_cmd', 'output', (-30.0, 30.0))  # %
    o_v.add_term(LinguisticTerm('BiasDown', 'trap', (-30.0, -30.0, -20.0, -10.0)))
    o_v.add_term(LinguisticTerm('Zero',     'tri',  (-5.0, 0.0, 5.0)))
    o_v.add_term(LinguisticTerm('BiasUp',   'trap', (10.0, 20.0, 30.0, 30.0)))
    kb.add_variable(o_v)

    # Правила (примерный набор; приоритеты отражают «жёсткость» ограничений)
    rules: List[Rule] = [
        Rule("R1_high_error_or_high_demand",
             antecedents=[('pressure_error_top', 'PB'), ('demand_total', 'HIGH')],
             consequents=[('pump_speed_cmd', 'HIGH')],
             connective='OR', weight=1.0, priority=2),

        Rule("R2_pos_error",
             antecedents=[('pressure_error_top', 'PS')],
             consequents=[('pump_speed_cmd', 'MED')],
             connective='AND', weight=0.9, priority=1),

        Rule("R3_zero_error_low_demand",
             antecedents=[('pressure_error_top', 'Z'), ('demand_total', 'LOW')],
             consequents=[('pump_speed_cmd', 'LOW')],
             connective='AND', weight=1.0, priority=1),

        Rule("R4_overpressure",
             antecedents=[('pressure_error_top', 'NB')],
             consequents=[('pump_speed_cmd', 'LOW')],
             connective='AND', weight=1.1, priority=2),

        Rule("R5_tank_low_save",
             antecedents=[('tank_level', 'LOW'), ('demand_total', 'LOW')],
             consequents=[('pump_speed_cmd', 'LOW')],
             connective='AND', weight=1.2, priority=3),

        Rule("R6_tank_low_but_need",
             antecedents=[('tank_level', 'LOW'), ('demand_total', 'HIGH')],
             consequents=[('pump_speed_cmd', 'MED')],
             connective='AND', weight=1.1, priority=3),

        Rule("R7_tank_high_and_need",
             antecedents=[('tank_level', 'HIGH'), ('demand_total', 'HIGH')],
             consequents=[('pump_speed_cmd', 'HIGH')],
             connective='AND', weight=1.0, priority=1),

        Rule("R8_upper_need_bias_up",
             antecedents=[('upper_share', 'HIGH'), ('demand_total', 'MED')],
             consequents=[('valve_bias_cmd', 'BiasUp')],
             connective='AND', weight=1.0, priority=1),

        Rule("R9_upper_need_bias_up_high",
             antecedents=[('upper_share', 'HIGH'), ('demand_total', 'HIGH')],
             consequents=[('valve_bias_cmd', 'BiasUp')],
             connective='AND', weight=1.1, priority=2),

        Rule("R10_lower_need_bias_down",
             antecedents=[('upper_share', 'LOW'), ('demand_total', 'MED')],
             consequents=[('valve_bias_cmd', 'BiasDown')],
             connective='AND', weight=1.0, priority=1),

        Rule("R11_balance_when_ok",
             antecedents=[('upper_share', 'MED'), ('pressure_error_top', 'Z')],
             consequents=[('valve_bias_cmd', 'Zero'), ('pump_speed_cmd', 'MED')],
             connective='AND', weight=1.0, priority=0),

        Rule("R12_small_overpressure_low_demand",
             antecedents=[('pressure_error_top', 'NS'), ('demand_total', 'LOW')],
             consequents=[('pump_speed_cmd', 'LOW')],
             connective='AND', weight=1.0, priority=1),
    ]
    for r in rules:
        kb.add_rule(r)

    return kb


# --------------------------
# 5. Дискретный симулятор здания
# --------------------------
@dataclass
class BuildingSim:
    floors: int = 12
    floor_height_m: float = 3.5
    pump_pmax_bar: float = 8.0
    pump_qmax_ls: float = 20.0
    friction_k_bar_per_ls: float = 0.02
    service_pressure_bar: float = 2.5
    setpoint_top_bar: float = 3.5
    tank_capacity_l: float = 10000.0
    tank_level_pct: float = 60.0
    city_inlet_ls: float = 6.0  # подмес из сети в бак
    rng_seed: int = 42

    def __post_init__(self):
        random.seed(self.rng_seed)
        self.valve_open_base = [1.0 for _ in range(self.floors)]
        self.pump_speed = 0.5  # начальная уставка
        self.time = 0

    @property
    def bar_per_floor(self) -> float:
        # ~0.098 бар/м * 3.5 м ≈ 0.34–0.35 бар на этаж
        return 0.35

    def demand_vector(self, t: int) -> List[float]:
        """Профиль спроса (л/с) с утренним/вечерним пиком."""
        base = []
        for i in range(self.floors):
            # суточные пики
            morning = 1.2 if (t % 24) in range(7, 10) else 1.0
            evening = 1.2 if (t % 24) in range(18, 21) else 1.0
            peak = max(morning, evening)
            noise = max(0.0, random.gauss(0.6, 0.15))
            # немного большей нагрузки у верхних этажей (например, офисы)
            upper_bias = 1.05 if i >= int(self.floors * 2 / 3) else 1.0
            base.append(peak * noise * upper_bias)
        # Масштабируем так, чтобы теоретический максимум близок к Qmax
        scale = (self.pump_qmax_ls / max(1.0, sum(base))) * 0.8
        return [q * scale for q in base]

    def apply_valve_bias(self, bias_percent: float) -> List[float]:
        """Смещает открытия клапанов в пользу верхней зоны, сохраняя разумный баланс."""
        openings = self.valve_open_base[:]
        bias = max(-30.0, min(30.0, bias_percent)) / 100.0
        top_start = int(self.floors * 2 / 3)
        for i in range(self.floors):
            if i >= top_start:
                openings[i] = min(1.0, openings[i] * (1.0 + 0.8 * abs(bias)))
            else:
                openings[i] = max(0.2, openings[i] * (1.0 - 0.5 * abs(bias)))
        return openings

    def step(self, pump_speed_cmd: float, valve_bias_cmd: float) -> Dict[str, float]:
        # Плавность изменения скорости насоса
        alpha = 0.3
        self.pump_speed = max(0.0, min(1.0, self.pump_speed + alpha * (pump_speed_cmd - self.pump_speed)))

        demands = self.demand_vector(self.time)  # л/с на этаж до ограничений
        openings = self.apply_valve_bias(valve_bias_cmd)

        # Предварительное выходное давление насоса
        p_out_pre = self.pump_pmax_bar * self.pump_speed

        # Грубая оценка — сначала без потерь, затем добавим потери на суммарный расход
        delivered = []
        for i, q_d in enumerate(demands):
            p_i = p_out_pre - i * self.bar_per_floor
            # коэффициент обеспеченности давлением (0..1)
            supply_ratio = 0.0 if p_i <= 0 else min(1.0, p_i / self.service_pressure_bar)
            q_i = q_d * openings[i] * supply_ratio
            delivered.append(q_i)
        q_total = sum(delivered)

        # Учет потерь -> исправленный напор
        p_out = max(0.0, p_out_pre - self.friction_k_bar_per_ls * q_total)

        # Пересчёт с новым давлением (одна итерация)
        delivered = []
        for i, q_d in enumerate(demands):
            p_i = p_out - i * self.bar_per_floor
            supply_ratio = 0.0 if p_i <= 0 else min(1.0, p_i / self.service_pressure_bar)
            q_i = q_d * openings[i] * supply_ratio
            delivered.append(q_i)
        q_total = sum(delivered)

        # Датчики
        p_top = max(0.0, p_out - (self.floors - 1) * self.bar_per_floor) + random.gauss(0.0, 0.05)
        e_top = self.setpoint_top_bar - p_top
        upper_sum = sum(delivered[int(self.floors * 2 / 3):])
        u_share = (upper_sum / q_total) if q_total > 1e-6 else 0.0
        d_tot = min(1.0, q_total / self.pump_qmax_ls)

        # Бак
        tank_l = self.tank_level_pct / 100.0 * self.tank_capacity_l
        q_in = self.city_inlet_ls * (0.6 + 0.4 * math.sin(2 * math.pi * (self.time % 24) / 24.0))  # суточная волна
        tank_l = max(0.0, min(self.tank_capacity_l, tank_l + (q_in - q_total)))
        self.tank_level_pct = 100.0 * tank_l / self.tank_capacity_l

        self.time += 1

        return {
            'p_out_bar': p_out,
            'p_top_bar': p_top,
            'error_top_bar': e_top,
            'q_total_ls': q_total,
            'demand_total_norm': d_tot,
            'upper_share': u_share,
            'tank_level_pct': self.tank_level_pct,
            'pump_speed': self.pump_speed
        }


# --------------------------
# 6. Контроллер верхнего уровня
# --------------------------
class WaterController:
    def __init__(self, kb: KnowledgeBase):
        self.engine = FuzzyEngine(kb)
        self.kb = kb

    def compute(self, sensors: Dict[str, float]) -> Dict[str, float]:
        inputs = {
            'pressure_error_top': sensors['error_top_bar'],
            'demand_total':       sensors['demand_total_norm'],
            'upper_share':        sensors['upper_share'],
            'tank_level':         sensors['tank_level_pct'],
        }
        outputs = self.engine.infer(inputs)
        return outputs


# --------------------------
# 7. Демонстрационный запуск
# --------------------------
def run_demo(steps: int = 60, seed: int = 42, neo4j_export: bool = False):
    kb = build_water_kb()
    sim = BuildingSim(rng_seed=seed)
    controller = WaterController(kb)

    if neo4j_export:
        # ПРИМЕР: поменяйте креды при необходимости
        kb.export_to_neo4j(uri="bolt://127.0.0.1:7687", user="neo4j", password="treugolnik", wipe=True)

    for t in range(steps):
        # Разовый опрос сенсоров с текущими управляющими из прошлого шага
        sensors_est = sim.step(sim.pump_speed, 0.0)  # сначала без смещения клапанов
        # Обмен с контроллером (фаззи-вывод)
        ctrl = controller.compute(sensors_est)
        # Применяем выработанные команды
        sensors = sim.step(ctrl['pump_speed_cmd'], ctrl['valve_bias_cmd'])
        # Отладочный вывод
        if (t + 1) % 5 == 0 or t == 0:
            print(
                f"t={t+1:03d} | "
                f"P_top={sensors['p_top_bar']:.2f} бар (e={sensors['error_top_bar']:.2f}) | "
                f"Q={sensors['q_total_ls']:.2f} л/с | "
                f"L_tank={sensors['tank_level_pct']:.1f}% | "
                f"u_pump={sensors['pump_speed']:.2f} | "
                f"D_tot={sensors['demand_total_norm']:.2f} | "
                f"U_share={sensors['upper_share']:.2f}"
            )

if __name__ == "__main__":
    # По умолчанию — быстрая демонстрация на 60 шагов, без Neo4j-выгрузки
    run_demo(steps=60, seed=7, neo4j_export= True)
