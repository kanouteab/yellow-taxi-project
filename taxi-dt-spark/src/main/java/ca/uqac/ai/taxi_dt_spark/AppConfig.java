package ca.uqac.ai.taxi_dt_spark;

import java.util.Arrays;
import java.util.List;

public class AppConfig {

    // === Fichiers ===
    // En local : le chemin de yellow_tripdata_2019-01.csv
    // Sur le cluster : le path sera passé en argument à TaxiApp.
    public static final String DEFAULT_CSV_PATH =
            "C:\\Users\\CanBec\\Downloads\\yellow_tripdata_2019-01\\yellow_tripdata_2019-01.csv";
    public static final boolean LOCAL_DEBUG = true;
    public static final double LOCAL_SAMPLE_FRACTION = 0.6;
    // === Label brut dans le CSV ====
    public static final String RAW_LABEL_COL = "payment_type";
    public static final String MAIN_LABEL   = "label";

    public static final String COL_STORE_FWD     = "store_and_fwd_flag";
    public static final String COL_STORE_FWD_IDX = "store_and_fwd_flag_indexed";

    // == Colonnes numériques conservées ==
    // On ignore les datetime (tpep_pickup_datetime, tpep_dropoff_datetime)
    public static List<String> numericColumns() {
        return Arrays.asList(
                "VendorID",
                "passenger_count",
                "trip_distance",
                "RatecodeID",
                "PULocationID",
                "DOLocationID",
                "fare_amount",
                "extra",
                "mta_tax",
                "tip_amount",
                "tolls_amount",
                "improvement_surcharge",
                "total_amount",
                "congestion_surcharge"
        );
    }

    // == Colonnes d’entrée du VectorAssembler ===
    // -> index de la variable catégorielle + colonnes numériques
    public static final String FEATURES_COL = "features";
    public static final String PREDICTION_COL = "prediction";
    public static final String PROBABILITY_COL = "probability";

    public static final String[] FEATURE_COLS = concat(
            new String[]{COL_STORE_FWD_IDX},
            numericColumns().toArray(new String[0])
    );

    // === Utilitaire simple pour concaténer des tableaux ===
    private static String[] concat(String[] a, String[] b) {
        String[] out = new String[a.length + b.length];
        System.arraycopy(a, 0, out, 0, a.length);
        System.arraycopy(b, 0, out, a.length, b.length);
        return out;
    }
}
