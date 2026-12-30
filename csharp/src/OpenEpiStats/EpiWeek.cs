using System;

namespace OpenEpiStats
{
    /// <summary>MMWR epidemiological weeks: they start on Sunday, and week 1 is the first with at least four days in the year.</summary>
    public static class EpiWeek
    {
        public static (int Year, int Week) Of(DateTime date)
        {
            // The year a week belongs to is the year its Wednesday falls in
            DateTime sunday = date.Date.AddDays(-(int)date.DayOfWeek), wednesday = sunday.AddDays(3);
            return (wednesday.Year, (wednesday.DayOfYear - 1) / 7 + 1);
        }
    }
}
