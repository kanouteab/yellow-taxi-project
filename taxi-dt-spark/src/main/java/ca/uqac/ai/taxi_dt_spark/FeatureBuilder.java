package ca.uqac.ai.taxi_dt_spark;

import org.apache.spark.ml.Pipeline;
import org.apache.spark.ml.PipelineModel;
import org.apache.spark.ml.PipelineStage;
import org.apache.spark.ml.feature.StringIndexer;
import org.apache.spark.ml.feature.VectorAssembler;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;

public class FeatureBuilder {

    public Dataset<Row> prepare(Dataset<Row> df) {

        // 1) Enlever les lignes sans label (payment_type)
        df = df.na().drop(new String[]{AppConfig.RAW_LABEL_COL});

        // 2) Remplacer les null dans les colonnes numériques (sinon VectorAssembler plante)
        df = df.na().fill(
                0.0,
                AppConfig.numericColumns().toArray(new String[0])
        );

        // 3) Indexer la variable catégorielle store_and_fwd_flag
        StringIndexer storeIndexer = new StringIndexer()
                .setInputCol(AppConfig.COL_STORE_FWD)      // "store_and_fwd_flag"
                .setOutputCol(AppConfig.COL_STORE_FWD_IDX) // "store_and_fwd_flag_indexed"
                .setHandleInvalid("keep");

        // 4) Indexer le label (payment_type) -> "label" numérique
        StringIndexer labelIndexer = new StringIndexer()
                .setInputCol(AppConfig.RAW_LABEL_COL)   // "payment_type"
                .setOutputCol(AppConfig.MAIN_LABEL)     // "label"
                .setHandleInvalid("keep");

        // 5) VectorAssembler : features = [store_and_fwd_flag_indexed, numériques...]
        VectorAssembler assembler = new VectorAssembler()
                .setInputCols(AppConfig.FEATURE_COLS)
                .setOutputCol(AppConfig.FEATURES_COL)
                .setHandleInvalid("keep");  // sécurité en plus

        // 6) Pipeline complet
        Pipeline pipeline = new Pipeline().setStages(new PipelineStage[]{
                storeIndexer,
                labelIndexer,
                assembler
        });

        PipelineModel model = pipeline.fit(df);
        Dataset<Row> withFeatures = model.transform(df);

        // 7) On garde juste ce qui sert à l’entraînement
        return withFeatures.select(
                AppConfig.FEATURES_COL,   // "features" (vector)
                AppConfig.MAIN_LABEL      // "label" (double indexé)
        );
    }
}
