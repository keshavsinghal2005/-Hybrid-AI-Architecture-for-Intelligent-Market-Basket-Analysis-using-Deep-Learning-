def clear_selection(self):
        # ... (no change)
            for var in self.vars.values(): var.set(False)
            self.update_selected_label()
    

    # MODIFIED: Get recommendations from all three models
    def show_recommendations(self):
    