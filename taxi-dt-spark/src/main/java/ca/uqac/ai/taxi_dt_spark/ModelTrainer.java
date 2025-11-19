package ca.uqac.ai.taxi_dt_spark;

import org.apache.spark.ml.Pipeline;
import org.apache.spark.ml.PipelineModel;
import org.apache.spark.ml.PipelineStage;
import org.apache.spark.ml.classification.DecisionTreeClassifier;
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;

public class ModelTrainer {

    public PipelineModel train(Dataset<Row> train) {

        // Modèle simple SANS validation croisée
        DecisionTreeClassifier dt = new DecisionTreeClassifier()
                .setLabelCol(AppConfig.MAIN_LABEL)
                .setFeaturesCol(AppConfig.FEATURES_COL)
                .setMaxDepth(10)
                .setMaxBins(512);

        Pipeline pipeline = new Pipeline()
                .setStages(new PipelineStage[]{ dt });

        long t0 = System.nanoTime();
        PipelineModel model = pipeline.fit(train);
        long elapsedMs = (System.nanoTime() - t0) / 1_000_000L;
        double elapsedSec = elapsedMs / 1000.0;

        System.out.println("=== Résumé entraînement ===");
        System.out.println("Temps d'entraînement (ms)  = " + elapsedMs);
        System.out.printf("Temps d'entraînement (sec) = %.3f s%n", elapsedSec);
        System.out.println("====================================");

        return model;
    }

    public void evaluate(PipelineModel model, Dataset<Row> test) {
        Dataset<Row> preds = model.transform(test);

        MulticlassClassificationEvaluator evaluator = new MulticlassClassificationEvaluator()
                .setLabelCol(AppConfig.MAIN_LABEL)
                .setPredictionCol(AppConfig.PREDICTION_COL)
                .setMetricName("accuracy");

        double acc = evaluator.evaluate(preds);
        System.out.println("Accuracy (test) = " + acc);
    }
}
