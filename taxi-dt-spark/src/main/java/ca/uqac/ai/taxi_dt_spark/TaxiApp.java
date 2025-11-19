package ca.uqac.ai.taxi_dt_spark;

import org.apache.spark.sql.SparkSession;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;

public class TaxiApp {

    public static void main(String[] args) {

        // 1) Démarrage Spark
        SparkSession spark = SparkSession.builder()
                .appName("NYC Taxi DecisionTree")
                .master("local[*]")   
                .getOrCreate();

        // Partage éventuel de la session
        SparkProvider.set(spark);

        System.out.println("== Spark initialisé ==");

        // 2) Chemin du CSV
        String path;
        if (args.length > 0) {
            // Cluster : spark-submit ... TaxiApp <PATH_CSV>
            path = args[0];
        } else {
            // Local
            path = AppConfig.DEFAULT_CSV_PATH;
        }

        System.out.println("Lecture CSV : " + path);

        Dataset<Row> raw = spark.read()
                .option("header", "true")
                .option("inferSchema", "true")
                .csv(path);

        // Mode debug local : sous-échantillonnage
        if (AppConfig.LOCAL_DEBUG) {
            raw = raw.sample(false, AppConfig.LOCAL_SAMPLE_FRACTION, 42L);
        }

        System.out.println("Total rows (après éventuel sample) = " + raw.count());
        raw.show(5, false);
        raw.printSchema();

        // 3) Features + label
        FeatureBuilder fb = new FeatureBuilder();
        Dataset<Row> prepared = fb.prepare(raw);

        System.out.println("Schéma après FeatureBuilder :");
        prepared.printSchema();

        // 4) Split train / test
        Dataset<Row>[] splits = prepared.randomSplit(new double[]{0.7, 0.3}, 1234L);
        Dataset<Row> train = splits[0];
        Dataset<Row> test  = splits[1];

        System.out.println("Train = " + train.count() + " | Test = " + test.count());

        // 5) Entraînement + évaluation
        ModelTrainer trainer = new ModelTrainer();
        var model = trainer.train(train);   
        trainer.evaluate(model, test);     

        System.out.println("=== Fin TaxiApp ===");
        spark.stop();
    }
}
