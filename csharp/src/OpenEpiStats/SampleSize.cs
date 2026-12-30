using System;

namespace OpenEpiStats
{
    /// <summary>People needed in each group.</summary>
    public sealed record GroupSizes(double First, double Second) { public double Total => First + Second; }

    /// <summary>Three methods for the same question. First is cases or exposed; Second is controls or unexposed.</summary>
    public sealed record TwoGroupSampleSize(GroupSizes Kelsey, GroupSizes Fleiss, GroupSizes FleissCorrected);

    /// <summary>How many people a study needs.</summary>
    public static class SampleSize
    {
        /// <summary>
        /// For unmatched case-control and cohort studies. <paramref name="first"/> and <paramref name="second"/> are the proportions to tell apart
        /// (exposure in cases and controls, or illness in exposed and unexposed). <paramref name="ratio"/> is second-group people per first-group person.
        /// </summary>
        public static TwoGroupSampleSize TwoGroups(double first, double second, double power = 0.8, double ratio = 1, double confidence = 0.95)
        {
            Check.Inside(first, nameof(first)); Check.Inside(second, nameof(second)); Check.Inside(power, nameof(power)); Check.Inside(confidence, nameof(confidence)); Check.Positive(ratio, nameof(ratio));
            if (first == second) throw new ArgumentException("The two proportions must be different.");
            double za = Distributions.NormalUpperQuantile((1 - confidence) / 2), zb = Distributions.NormalUpperQuantile(1 - power);
            double p = (first + ratio * second) / (1 + ratio), pq = p * (1 - p), d = Math.Abs(first - second);
            double kelsey = (za + zb) * (za + zb) * pq * (ratio + 1) / (d * d * ratio);
            double root = za * Math.Sqrt((ratio + 1) * pq) + zb * Math.Sqrt(ratio * first * (1 - first) + second * (1 - second));
            double fleiss = root * root / (ratio * d * d), k = 1 + Math.Sqrt(1 + 2 * (ratio + 1) / (fleiss * ratio * d));
            GroupSizes Up(double n) => new GroupSizes(Math.Ceiling(n), Math.Ceiling(n * ratio));
            return new TwoGroupSampleSize(Up(kelsey), Up(fleiss), Up(fleiss * k * k / 4));
        }

        /// <summary>
        /// People per cluster for a survey estimating a proportion to within <paramref name="margin"/>. Multiply by the number of clusters for the total.
        /// Follows Epi Info in rounding to the nearest person before applying the design effect.
        /// </summary>
        public static double PopulationSurvey(double population, double expected, double margin, double confidence = 0.95, double designEffect = 1, int clusters = 1)
        {
            Check.Positive(population, nameof(population)); Check.Inside(expected, nameof(expected)); Check.Inside(margin, nameof(margin)); Check.Inside(confidence, nameof(confidence));
            Check.Positive(designEffect, nameof(designEffect)); if (clusters < 1) throw new ArgumentOutOfRangeException(nameof(clusters));
            double z = Distributions.NormalUpperQuantile((1 - confidence) / 2), n = z * z * expected * (1 - expected) / (margin * margin);
            return Math.Ceiling(designEffect * Math.Round(n / (1 + n / population)) / clusters);
        }

        /// <summary>First-group proportion that gives this odds ratio against the second.</summary>
        public static double ProportionFromOddsRatio(double oddsRatio, double second) => second * oddsRatio / (1 + second * (oddsRatio - 1));
        public static double OddsRatioFromProportions(double first, double second) => first * (1 - second) / (second * (1 - first));
        public static double RiskRatioFromOddsRatio(double oddsRatio, double second) => ProportionFromOddsRatio(oddsRatio, second) / second;
        public static double OddsRatioFromRiskRatio(double riskRatio, double second) => OddsRatioFromProportions(riskRatio * second, second);
    }
}
