package ca.uqac.ai.taxi_dt_spark;

import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;

import static org.apache.spark.sql.functions.col;

public class DataLoader {

    public Dataset<Row> load(String path) {
        SparkSession spark = SparkProvider.get();

        System.out.println("Lecture dataset : " + path);
        System.out.println("Working dir = " + System.getProperty("user.dir"));

        Dataset<Row> df = spark.read()
                .option("header", "true")
                .option("inferSchema", "true")
                .csv(path);

        System.out.println("Schéma brut :");
        df.printSchema();

        // On renomme payment_type -> label
        df = df.withColumnRenamed(AppConfig.RAW_LABEL_COL, AppConfig.MAIN_LABEL);

        // On enlève les colonnes datetime (non utilisées dans ce projet)
        df = df.drop("tpep_pickup_datetime", "tpep_dropoff_datetime");

        // Optionnel : filtrer les lignes où le label est null
        df = df.filter(col(AppConfig.MAIN_LABEL).isNotNull());

        System.out.println("Schéma après préparation DataLoader :");
        df.printSchema();
        df.show(5, false);

        return df;
    }
}
