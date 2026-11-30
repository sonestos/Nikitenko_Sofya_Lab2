"""Train-fitted preprocessing for the raw apartment listings."""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted


HOUSE_MAPPING = {
    "панельный": "панельный",
    "панель": "панельный",
    "панельный дом": "панельный",
    "панельн.": "панельный",
    "кирпичный": "кирпичный",
    "кирпич": "кирпичный",
    "кирпичный дом": "кирпичный",
    "монолитный": "монолитный",
    "монолит": "монолитный",
    "монолитный дом": "монолитный",
    "блочный": "блочный",
    "блочн.": "блочный",
    "блочный дом": "блочный",
    "деревянный": "деревянный",
    "деревянный дом": "деревянный",
    "дерево": "деревянный",
    "деревянн.": "деревянный",
    "деревян.": "деревянный",
}
ROOM_MAP = {
    "студия": "2-комн.",
    "1-комн.": "3-комн.",
    "2-комн.": "4-комн.",
    "3-комн.": "5-комн.",
    "4-комн.": "5-комн.",
    "5-комн.": "5-комн.",
}

RAW_NUMERIC_FEATURES = [
    "year_built", "floors_total", "floor", "elevator", "total_area",
    "living_area", "kitchen_area", "ceiling_height", "appliances",
    "metro_distance_m", "distance_to_center_km", "pets_allowed", "max_tenants",
]
METRO_FLAGS = ["metro_distance_unknown"]
NUMERIC_FEATURES = RAW_NUMERIC_FEATURES + METRO_FLAGS
CATEGORICAL_FEATURES = [
    "district", "house_type", "rooms", "renovation", "furniture",
    "balcony", "parking", "seller_type",
]
COMPACT_NUMERIC_FEATURES = [
    "total_area", "distance_to_center_km", "year_built", "floor", "floors_total",
    "metro_distance_m", "metro_distance_unknown",
]
COMPACT_CATEGORICAL_FEATURES = [
    "rooms", "district", "renovation", "furniture", "house_type",
]
AREA_COLUMNS = ["total_area", "living_area"]
UNKNOWN = "не указано"


def _group_stat(values, groups, statistic="median"):
    if statistic == "mode":
        return values.dropna().groupby(groups).agg(lambda group: group.mode().iloc[0])
    return values.groupby(groups).median()


def _room_counts(rooms):
    counts = rooms.str.extract(r"^(\d+)-", expand=False).astype(float)
    return counts.mask(rooms.eq("студия").fillna(False), 0)


class AreaConflictResolver:

    @staticmethod
    def _inputs(target):
        other = "total_area" if target == "living_area" else "living_area"
        return [other, "kitchen_area"]

    def fit(self, reference):
        self.models_ = {}
        groups = [(None, reference), *reference.groupby("rooms")]
        for room, rows in groups:
            if len(rows) < 2:
                continue
            for target in AREA_COLUMNS:
                scaler = StandardScaler()
                inputs = scaler.fit_transform(rows[self._inputs(target)])
                model = NearestNeighbors(n_neighbors=min(15, len(rows) - 1)).fit(inputs)
                distances, _ = model.kneighbors()
                typical_distance = max(float(pd.Series(distances.mean(axis=1)).median()), 1e-8)
                self.models_[target, room] = scaler, model, typical_distance
        return self

    def compare(self, rows, candidates=None):
        result = rows[["rooms", *AREA_COLUMNS, "kitchen_area"]].copy()
        known = result.dropna(subset=[*AREA_COLUMNS, "kitchen_area"])
        for target in AREA_COLUMNS:
            estimate = f"{target}_candidate"
            score = f"{target}_distance"
            result[estimate] = float("nan") if candidates is None else candidates[target]
            result[score] = float("nan")
            for room, group in known.groupby("rooms", dropna=False):
                model_info = self.models_.get((target, room), self.models_.get((target, None)))
                if model_info is None:
                    continue
                scaler, model, typical_distance = model_info
                inputs = scaler.transform(group[self._inputs(target)])
                if candidates is None:
                    result.loc[group.index, estimate] = model.predict(inputs)
                distances, _ = model.kneighbors(inputs)
                result.loc[group.index, score] = distances.mean(axis=1) / typical_distance

        living = result["living_area_candidate"]
        total = result["total_area_candidate"]
        kitchen = result["kitchen_area"]
        living_valid = living.gt(0) & (living + kitchen - result["total_area"]).round(8).le(0)
        total_valid = total.gt(0) & (result["living_area"] + kitchen - total).round(8).le(0)
        living_valid &= result["living_area_distance"].notna()
        total_valid &= result["total_area_distance"].notna()
        result["living_area_valid"] = living_valid
        result["total_area_valid"] = total_valid
        result["suspected_area"] = "fallback"
        result.loc[living_valid, "suspected_area"] = "living_area"
        prefer_total = total_valid & (
            ~living_valid | result["total_area_distance"].lt(result["living_area_distance"])
        )
        result.loc[prefer_total, "suspected_area"] = "total_area"
        return result


class ApartmentCleaner(TransformerMixin, BaseEstimator):
   
    area_strategy = "knn"
    living_area_method = None

    def __init__(
        self, house_mapping=HOUSE_MAPPING, room_map=ROOM_MAP,
        area_strategy="room_bounds", living_area_method="remaining_share",
        include_max_tenants=True,
        neutral_metro_distance=False,
        fill_district_by_center=False,
        metro_unknown_value=99999,
    ):
        self.house_mapping = house_mapping
        self.room_map = room_map
        self.area_strategy = area_strategy
        self.living_area_method = living_area_method
        self.include_max_tenants = include_max_tenants
        self.neutral_metro_distance = neutral_metro_distance
        self.fill_district_by_center = fill_district_by_center
        self.metro_unknown_value = metro_unknown_value

    def _numeric_features(self):
        numeric = RAW_NUMERIC_FEATURES.copy()
        if not self.include_max_tenants:
            numeric.remove("max_tenants")
        return numeric

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "group_fills_")
        columns = self._numeric_features() + CATEGORICAL_FEATURES + METRO_FLAGS
        return pd.Index(columns).to_numpy(dtype=object)

    def _normalize(self, X):
        if self.area_strategy == "ignore_living":
            X = X.assign(living_area=float("nan"))
        numeric = self._numeric_features()
        data = X.loc[:, numeric + CATEGORICAL_FEATURES].copy()
        for column in numeric + ["balcony"]:
            data[column] = pd.to_numeric(data[column], errors="coerce").astype(float)
        for column in CATEGORICAL_FEATURES:
            if column != "balcony":
                data[column] = data[column].astype("string").str.strip().replace("", pd.NA)

        house = data["house_type"].str.lower()
        data["house_type"] = house.map(self.house_mapping).fillna(house)

        metro = data["metro_distance_m"]
        metro_unknown = metro.isna() | metro.isin([99999, -1])
        data["metro_distance_unknown"] = metro_unknown.astype(int)
        data["metro_distance_m"] = metro.mask(metro_unknown)
        ceiling = data["ceiling_height"]
        data["ceiling_height"] = ceiling.where(ceiling.gt(0) & ceiling.le(4))

        floor = data["floor"]
        data["floor"] = floor.where(floor.ge(1) & floor.le(data["floors_total"]))
        for column in AREA_COLUMNS + ["kitchen_area"]:
            data[column] = data[column].where(data[column].gt(0))
        return data

    def _mask_area_outliers(self, data, protected=None):
        rooms = data["rooms"]
        reference_rooms = rooms.map(self.room_map).fillna(rooms)
        for column in AREA_COLUMNS:
            limit = reference_rooms.map(self.area_upper_[column])
            outlier = data[column].gt(limit)
            data[column] = data[column].mask(outlier if protected is None else outlier & ~protected)
        return data

    def _area_conflict(self, data):
        kitchen = self._studio_kitchen(data)
        total, living = data["total_area"], data["living_area"]
        excess = (living + kitchen - total).round(8)
        return living.gt(total) | excess.gt(0)

    def _studio_kitchen(self, data):
        kitchen = data["kitchen_area"]
        is_studio = data["rooms"].eq("студия").fillna(False)
        return kitchen.mask(is_studio & kitchen.isna(), 0)

    def _mask_inconsistent_area(self, data, conflict):
        rooms = data["rooms"]
        living_dev = (data["living_area"] - rooms.map(self.area_medians_["living_area"])).abs()
        living_dev = living_dev / rooms.map(self.area_iqr_["living_area"])
        total_dev = (data["total_area"] - rooms.map(self.area_medians_["total_area"])).abs()
        total_dev = total_dev / rooms.map(self.area_iqr_["total_area"])
        suspect_total = conflict & total_dev.gt(living_dev)
        data["total_area"] = data["total_area"].mask(suspect_total)
        data["living_area"] = data["living_area"].mask(conflict & ~suspect_total)
        return data

    def _area_hypotheses(self, data):
        rows = data.loc[self._area_conflict(data)]
        rows = rows.assign(kitchen_area=self._studio_kitchen(rows))
        if not hasattr(self, "remaining_share_by_rooms_"):
            return self.area_resolver_.compare(rows)
        share = self._remaining_share(rows)
        candidates = pd.DataFrame({
            "total_area": (rows["living_area"] + rows["kitchen_area"]) / (1 - share),
            "living_area": self._living_area_from_share(rows),
        })
        return self.area_resolver_.compare(rows, candidates)

    def _remaining_share(self, data):
        return data["rooms"].map(self.remaining_share_by_rooms_).fillna(self.remaining_share_median_)

    def _living_area_from_share(self, data):
        total = data["total_area"]
        return total - data["kitchen_area"] - total * self._remaining_share(data)

    def _room_bound_repairs(self, data):
        rows = data.loc[self._area_conflict(data), ["rooms", *AREA_COLUMNS, "kitchen_area"]].copy()
        rows["kitchen_area"] = self._studio_kitchen(rows)
        for column in AREA_COLUMNS:
            rows[f"{column}_upper"] = rows["rooms"].map(self.area_upper_[column])
        total_high = rows["total_area"].gt(rows["total_area_upper"])
        living_high = rows["living_area"].gt(rows["living_area_upper"])
        both = total_high & living_high
        rows["suspected_area"] = "living_area"
        rows.loc[total_high & ~living_high, "suspected_area"] = "total_area"
        rows.loc[both, "suspected_area"] = "both"
        rows["total_area_repaired"] = rows["total_area"].mask(
            total_high, (rows["living_area"] + rows["kitchen_area"]) / (1 - self._remaining_share(rows))
        )
        median_total = rows["rooms"].map(self.area_medians_["total_area"])
        rows["total_area_repaired"] = rows["total_area_repaired"].mask(both, median_total)
        repaired = rows.assign(total_area=rows["total_area_repaired"])
        rows["living_area_repaired"] = rows["living_area"].where(
            total_high & ~living_high, self._living_area_from_share(repaired)
        )
        rows["living_area_repaired"] = rows["living_area_repaired"].where(rows["living_area_repaired"].gt(0))
        return rows

    def area_hypotheses(self, X):
        """Return both estimates, scores and the selected hypothesis for each conflict."""
        if self.area_strategy == "room_bounds":
            check_is_fitted(self, "group_fills_")
            return self._room_bound_repairs(self._normalize(X))
        check_is_fitted(self, "area_resolver_")
        if self.area_resolver_ is None:
            raise ValueError("KNN hypotheses are available only with area_strategy='knn'.")
        data = self._mask_area_outliers(self._normalize(X))
        return self._area_hypotheses(data)

    def _repair_inconsistent_area(self, data):
        if self.area_strategy == "room_bounds":
            repairs = self._room_bound_repairs(data)
            self._mask_area_outliers(data, protected=data.index.isin(repairs.index))
            for column in AREA_COLUMNS:
                data.loc[repairs.index, column] = repairs[f"{column}_repaired"]
            return data
        if getattr(self, "area_resolver_", None) is None:
            return self._mask_inconsistent_area(data, self._area_conflict(data))

        hypotheses = self._area_hypotheses(data)
        for target in AREA_COLUMNS:
            estimates = hypotheses.loc[hypotheses["suspected_area"].eq(target), f"{target}_candidate"]
            data.loc[estimates.index, target] = estimates
        fallback = hypotheses.loc[hypotheses["suspected_area"].eq("fallback")].index
        if len(fallback):
            self._mask_inconsistent_area(data, data.index.isin(fallback))
        return data

    def fit(self, X, y=None):
        if self.area_strategy not in {"room_bounds", "knn", "iqr", "ignore_living"}:
            raise ValueError(f"Unknown area strategy: {self.area_strategy}")
        data = self._normalize(X)
        areas = data.groupby("rooms")[AREA_COLUMNS]
        q1, q3 = areas.quantile(0.25), areas.quantile(0.75)
        self.area_upper_ = q3 + 1.5 * (q3 - q1)
        reference_data = self._mask_area_outliers(data.copy())
        if self.area_strategy != "room_bounds":
            data = reference_data
        valid = reference_data[AREA_COLUMNS].notna().all(axis=1)
        valid &= self._studio_kitchen(reference_data).notna() & ~self._area_conflict(reference_data)
        valid_areas = reference_data.loc[valid].copy()
        valid_areas["kitchen_area"] = self._studio_kitchen(valid_areas)
        self.area_resolver_ = (
            AreaConflictResolver().fit(valid_areas) if self.area_strategy == "knn" else None
        )
        reference = valid_areas.groupby("rooms")[AREA_COLUMNS]
        self.area_medians_ = reference.median()
        self.area_iqr_ = (reference.quantile(0.75) - reference.quantile(0.25)).replace(0, float("nan"))
        total = valid_areas["total_area"]
        remainder = total - valid_areas["living_area"] - valid_areas["kitchen_area"]
        share = remainder.clip(lower=0) / total
        self.remaining_share_by_rooms_ = share.groupby(valid_areas["rooms"]).median()
        self.remaining_share_median_ = share.median()
        self.living_area_median_ = valid_areas["living_area"].median()
        self._repair_inconsistent_area(data)

        decades = data["year_built"].floordiv(10).mul(10)
        self.group_fills_ = {
            "year_built": _group_stat(data["year_built"], data["floors_total"]),
            "floor": _group_stat(data["floor"], data["floors_total"]),
            "ceiling_decade": _group_stat(data["ceiling_height"], decades),
            "ceiling_house": _group_stat(data["ceiling_height"], data["house_type"]),
            "furniture": _group_stat(data["furniture"], data["renovation"], "mode"),
            "total_area": _group_stat(data["total_area"], data["rooms"]),
            "kitchen_area": _group_stat(data["kitchen_area"], data["rooms"]),
        }
        self.medians_ = data[
            ["year_built", "floors_total", "floor", "ceiling_height", "total_area",
             "kitchen_area", "distance_to_center_km"]
        ].median()
        mode_columns = ["furniture", "elevator", "appliances", "pets_allowed"]
        if self.include_max_tenants:
            self.group_fills_["max_tenants"] = _group_stat(data["max_tenants"], data["rooms"], "mode")
            mode_columns.append("max_tenants")
        self.modes_ = data[mode_columns].mode().iloc[0]
        if self.fill_district_by_center:
            districts = data["district"].mask(data["district"].eq(UNKNOWN))
            center_band = data["distance_to_center_km"].floordiv(1)
            self.district_by_center_ = _group_stat(districts, center_band, "mode").sort_index()
            district_modes = districts.mode()
            self.district_mode_ = district_modes.iloc[0] if not district_modes.empty else UNKNOWN
        if self.neutral_metro_distance:
            known_distance = data["metro_distance_m"].dropna()
            self.metro_distance_fill_ = known_distance.mean() if not known_distance.empty else 0.0
        return self

    def transform(self, X):
        check_is_fitted(self, "group_fills_")
        data = self._normalize(X)
        if self.area_strategy != "room_bounds":
            self._mask_area_outliers(data)
        self._repair_inconsistent_area(data)

        fill = self.group_fills_
        medians, modes = self.medians_, self.modes_
        floors = data["floors_total"]
        rooms = data["rooms"]
        original_decade = data["year_built"].floordiv(10).mul(10)

        year = data["year_built"].fillna(floors.map(fill["year_built"])).fillna(medians["year_built"])
        data["year_built"] = year.round()
        data["floors_total"] = floors.fillna(medians["floors_total"]).round().clip(lower=1)
        floor = data["floor"].fillna(floors.map(fill["floor"])).fillna(medians["floor"])
        data["floor"] = floor.round().clip(lower=1, upper=data["floors_total"])

        data["ceiling_height"] = (
            data["ceiling_height"].fillna(original_decade.map(fill["ceiling_decade"]))
            .fillna(data["house_type"].map(fill["ceiling_house"])).fillna(medians["ceiling_height"])
        )
        furniture = data["furniture"].fillna(data["renovation"].map(fill["furniture"]))
        data["furniture"] = furniture.fillna(modes["furniture"])
        if self.include_max_tenants:
            tenants = data["max_tenants"].fillna(rooms.map(fill["max_tenants"]))
            data["max_tenants"] = tenants.fillna(modes["max_tenants"])

        data["total_area"] = data["total_area"].fillna(rooms.map(fill["total_area"])).fillna(medians["total_area"])
        kitchen = self._studio_kitchen(data)
        kitchen = kitchen.where(kitchen.lt(data["total_area"]))
        kitchen = kitchen.fillna(rooms.map(fill["kitchen_area"])).fillna(medians["kitchen_area"])
        data["kitchen_area"] = kitchen.where(kitchen.lt(data["total_area"]), data["total_area"] * 0.5)
        data["living_area"] = data["living_area"].mask(self._area_conflict(data))
        if self.living_area_method == "remaining_share" and self.area_strategy != "ignore_living":
            candidate = self._living_area_from_share(data)
            fallback = rooms.map(self.area_medians_["living_area"]).fillna(self.living_area_median_)
            available = data["total_area"] - data["kitchen_area"]
            predicted = candidate.where(candidate.gt(0), fallback).clip(upper=available)
            data["living_area"] = data["living_area"].fillna(predicted)

        metro_fill = self.metro_distance_fill_ if self.neutral_metro_distance else self.metro_unknown_value
        data["metro_distance_m"] = data["metro_distance_m"].fillna(metro_fill)
        data["distance_to_center_km"] = data["distance_to_center_km"].fillna(medians["distance_to_center_km"])
        if self.fill_district_by_center and not self.district_by_center_.empty:
            missing_district = data["district"].isna() | data["district"].eq(UNKNOWN)
            center_band = data.loc[missing_district, "distance_to_center_km"].floordiv(1)
            nearest = self.district_by_center_.reindex(center_band, method="nearest")
            data.loc[missing_district, "district"] = nearest.to_numpy()
            data["district"] = data["district"].fillna(self.district_mode_)
        for column in ["elevator", "appliances", "pets_allowed"]:
            data[column] = data[column].fillna(modes[column])
        data["balcony"] = data["balcony"].map(lambda count: f"{count:g}", na_action="ignore")
        data[CATEGORICAL_FEATURES] = data[CATEGORICAL_FEATURES].fillna(UNKNOWN)
        return data


class LivingAreaFiller(TransformerMixin, BaseEstimator):
    
    def __init__(self, method="median"):
        self.method = method

    def _predictors(self, data):
        room_count = _room_counts(data["rooms"])
        return data[["total_area", "kitchen_area"]].assign(
            room_count=room_count.fillna(self.room_count_median_)
        )

    def fit(self, X, y=None):
        if self.method != "median":
            raise ValueError("The comparison baseline uses the room-group median.")
        known = X.loc[X["living_area"].notna()]
        if known.empty:
            raise ValueError("At least one known living area is required to fit the imputer.")
        self.feature_names_in_ = X.columns.to_numpy(dtype=object)
        self.overall_median_ = known["living_area"].median()
        self.room_medians_ = known.groupby("rooms")["living_area"].median()
        return self

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "room_medians_")
        return self.feature_names_in_.copy() if input_features is None else pd.Index(input_features).to_numpy()

    def transform(self, X):
        check_is_fitted(self, "room_medians_")
        data = X.copy()
        missing = data["living_area"].isna()
        if missing.any():
            rows = data.loc[missing]
            if self.method == "median":
                predicted = rows["rooms"].map(self.room_medians_).fillna(self.overall_median_)
            else:
                predicted = pd.Series(self.model_.predict(self._predictors(rows)), index=rows.index)
            upper = rows["total_area"] - rows["kitchen_area"]
            data.loc[missing, "living_area"] = predicted.clip(lower=0.01).clip(upper=upper)
        return data


def _add_apartment_features(data, *, features):
    data = data.copy()
    if "living_area_per_room" in features:
        rooms = _room_counts(data["rooms"]).clip(lower=1)
        data["living_area_per_room"] = data["living_area"].div(rooms)
    if "apartment_volume" in features:
        data["apartment_volume"] = data["total_area"] * data["ceiling_height"]
    if "room_count" in features:
        data["room_count"] = _room_counts(data["rooms"]).clip(lower=1)
    return data


def _apartment_feature_names(transformer, input_features):
    return [*input_features, *transformer.kw_args["features"]]


def build_preprocessor(
    cleaner, living_area_method="remaining_share", *, feature_set="full",
    include_max_tenants=True,
    engineered_features=(), drop_features=(), underground_parking_only=False,
    two_balconies_only=False, neutral_metro_distance=False,
):
    if living_area_method not in {"remaining_share", "median"}:
        raise ValueError(f"Unknown living-area method: {living_area_method}")
    if feature_set == "full":
        numeric = NUMERIC_FEATURES.copy()
        categorical = CATEGORICAL_FEATURES
    elif feature_set in {"compact", "compact_tenants"}:
        numeric = COMPACT_NUMERIC_FEATURES.copy()
        if feature_set == "compact_tenants":
            numeric.append("max_tenants")
        categorical = COMPACT_CATEGORICAL_FEATURES
    else:
        raise ValueError(f"Unknown feature set: {feature_set}")
    if not include_max_tenants and "max_tenants" in numeric:
        numeric.remove("max_tenants")
    cleaner = clone(cleaner).set_params(
        living_area_method=living_area_method, include_max_tenants=include_max_tenants,
        neutral_metro_distance=neutral_metro_distance,
    )
    steps = [("clean", cleaner)]
    if cleaner.area_strategy == "ignore_living":
        if "living_area" in numeric:
            numeric.remove("living_area")
    elif living_area_method == "median":
        steps.append(("living_area", LivingAreaFiller()))
    if engineered_features:
        steps.append(("engineered", FunctionTransformer(
            _add_apartment_features, kw_args={"features": engineered_features},
            feature_names_out=_apartment_feature_names,
        )))
    numeric = [name for name in [*numeric, *engineered_features] if name not in drop_features]
    categorical = [name for name in categorical if name not in drop_features]
    if underground_parking_only and "parking" in categorical:
        categorical.remove("parking")
        parking_encoder = (
            "underground_parking",
            OneHotEncoder(categories=[["подземная"]], handle_unknown="ignore", sparse_output=False),
            ["parking"],
        )
    else:
        parking_encoder = None
    nullable_numeric = [name for name in ("living_area_per_room", "room_count") if name in numeric]
    numeric = [name for name in numeric if name not in nullable_numeric]
    transformers = [
            ("numeric", StandardScaler(), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ]
    if parking_encoder is not None:
        transformers.append(parking_encoder)
    if two_balconies_only and "balcony" in categorical:
        categorical.remove("balcony")
        transformers.append((
            "two_balconies",
            OneHotEncoder(categories=[["2"]], handle_unknown="ignore", sparse_output=False),
            ["balcony"],
        ))
    for name in nullable_numeric:
        strategy = "most_frequent" if name == "room_count" else "median"
        transformers.append((name, Pipeline([
            ("fill", SimpleImputer(strategy=strategy, keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), [name]))
    if feature_set != "full":
        transformers.append((
            "selected_categories",
            OneHotEncoder(
                categories=[["подземная"], ["2"], ["агентство"]],
                handle_unknown="ignore", sparse_output=False,
            ),
            ["parking", "balcony", "seller_type"],
        ))
    encoder = ColumnTransformer(
        transformers,
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    return Pipeline([*steps, ("encode", encoder)])
