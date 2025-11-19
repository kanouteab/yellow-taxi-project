package ca.uqac.ai.taxi_dt_spark;

import org.apache.spark.sql.SparkSession;

public class SparkProvider {

    private static SparkSession spark;

    public static SparkSession get() {
        if (spark == null) {
            // Logique de secours pour le mode local direct ou les tests unitaires
            spark = SparkSession.builder()
                    .appName("Taxi-DT-Spark-Local")
                    .master("local[*]")
                    .getOrCreate();
        }
        return spark;
    }

    // Méthode pour injecter la SparkSession créée par le Driver
    public static void set(SparkSession s) {
        spark = s;
    }

    public static void stop() {
        if (spark != null) {
            spark.stop();
            spark = null;
        }
    }
}